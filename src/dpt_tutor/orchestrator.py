"""Orchestrator (meta-agent): decides which agent runs next and writes every step to the student log.

Flow (Study3_V3 1.docx, Fig. 1):
    SQ answer  -> DA(SQ)  -> NEEDS SUPPORT: show the fixed explanation; always continue to TQ1
    TQ1 answer -> DA(TQ1) -> CORRECT: done
                          -> NEEDS SUPPORT: MA (answer + DA result, D1) -> FC category -> FC tutor dialogue
    tutor turns until the FC completes Task D or hits FC_MAX_TURNS
    resubmit TQ1 (any time during the tutor dialogue) -> DA(TQ1) on the revised answer -> done
The routing is plain code, not an LLM: it must be predictable and loggable (D7).
Not yet: TQ2 retest and the DA -> MA -> FC loop (D4).
"""
import datetime
import uuid
from types import SimpleNamespace
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage

from dpt_tutor.agents import diagnostic, feedback, misconception
from dpt_tutor.store import Store, now
from dpt_tutor.utils import text_of

# FC category when the DA says NEEDS SUPPORT but the MA found only CORRECT EXPLANATION (D7)
FC_CATEGORY_ON_DISAGREEMENT = "OTHERS"


def _da_summary(out: dict) -> dict:
    r = out["llm_result"]
    return {
        "verdict": out["final_verdict"],
        "llm_verdict": r.verdict.value,
        "override_reason": out["override_reason"],
        "evidence_flags": out["evidence_flags"],
        "elements": [e.model_dump() for e in r.elements],
        "missing_elements": [e.element_id for e in r.elements if not e.present],
        "justification": r.justification,
        "support_text": out["support_text"],
    }


def dialogue(fc_session: dict) -> list:
    return [{"role": "student" if isinstance(m, HumanMessage) else "tutor", "text": text_of(m)}
            for m in fc_session["history"]]


class Orchestrator:
    def __init__(self, store: Store = None):
        self.store = store or Store()
        self._fc = {}          # session_id -> live FC session (holds message objects, kept in memory)

    def _save(self, state: dict) -> dict:
        self.store.save_session(state)
        return state

    def start(self, participant: Optional[str] = None) -> dict:
        participant = (participant or "").strip() or f"anon_{datetime.datetime.now():%H%M%S}"
        state = {
            "session_id": uuid.uuid4().hex[:12], "participant": participant, "created_at": now(),
            "step": "SQ",           # SQ -> TQ1 -> TUTOR -> DONE
            "sq": None, "tq1": None, "ma": None, "fc_category": None,
            "da_ma_disagreement": None, "fc": None, "tq1_revised": None, "outcome": None,
        }
        self.store.log(state["session_id"], "ORCH", "session_started", {"participant": participant})
        return self._save(state)

    def submit_sq(self, state: dict, response: str) -> dict:
        """Returns the state; state['sq']['support_text'] is the explanation to show (None if CORRECT)."""
        out = diagnostic.diagnose(state["participant"], "SQ", None, response)
        da = _da_summary(out)
        state["sq"] = {"response": response, **da}
        self.store.log(state["session_id"], "DA", "sq_diagnosed", {"response": response, **da})
        state["step"] = "TQ1"
        return self._save(state)

    def submit_tq1(self, state: dict, selected_answer: str, reasoning: str) -> dict:
        """DA on TQ1; on NEEDS SUPPORT runs the MA and starts the FC (the first tutor message is in state['fc'])."""
        sid = state["session_id"]
        out = diagnostic.diagnose(state["participant"], "TQ1", selected_answer, reasoning)
        da = _da_summary(out)
        state["tq1"] = {"selected_answer": selected_answer, "response": reasoning, **da}
        self.store.log(sid, "DA", "tq1_diagnosed", {"selected_answer": selected_answer, "response": reasoning, **da})

        if da["verdict"] == diagnostic.Verdict.CORRECT.value:
            state["step"], state["outcome"] = "DONE", "tq1_correct"
            self.store.log(sid, "ORCH", "session_end", {"outcome": state["outcome"]})
            return self._save(state)

        # D1: MA only on NEEDS SUPPORT, with the student's answer + the DA result
        result = misconception.classify(state["participant"], selected_answer, reasoning,
                                        misconception.da_context_from_state(out))
        rows = misconception.to_rows(state["participant"], selected_answer, result)
        labels = [r["category"] for r in rows]
        state["ma"] = {"labels": labels, "assignments": rows}
        self.store.log(sid, "MA", "ma_classified", state["ma"])

        category = feedback.fc_category(labels)
        state["da_ma_disagreement"] = category is None
        if category is None:      # MA says correct, DA says needs support: the DA decides (D1, D7)
            category = FC_CATEGORY_ON_DISAGREEMENT
            self.store.log(sid, "ORCH", "da_ma_disagreement",
                           {"da_verdict": da["verdict"], "ma_labels": labels, "fc_category_used": category})
        state["fc_category"] = category

        fc = feedback.start_session(SimpleNamespace(student_id=state["participant"], fc_category=category,
                                                    tq1_answer=selected_answer, tq1_reasoning=reasoning))
        self._fc[sid] = fc
        state["step"] = "TUTOR"
        self._after_fc_turn(state, fc)
        return self._save(state)

    def resume(self, participant: str) -> Optional[dict]:
        """Latest session of this participant code, or None."""
        return self.store.latest_session(participant)

    def _fc_session(self, state: dict) -> dict:
        """The live FC session; rebuilt from the stored state after a restart."""
        sid = state["session_id"]
        if sid not in self._fc:
            f = state["fc"]
            self._fc[sid] = {
                "student_id": state["participant"], "fc_category": state["fc_category"],
                "tq1_answer": state["tq1"]["selected_answer"], "tq1_reasoning": state["tq1"]["response"],
                "history": [HumanMessage(content=m["text"]) if m["role"] == "student" else AIMessage(content=m["text"])
                            for m in f["dialogue"]],
                "tracked": f["tracked"], "student_input": None, "draft": None, "calc_results": [],
                "guard_violations": [], "regenerations": 0, "log": [],
                "done": f["status"] != "in progress", "status": f["status"],
            }
        return self._fc[sid]

    def resubmit_tq1(self, state: dict, selected_answer: str, reasoning: str) -> dict:
        """The student revises (or confirms) the TQ1 answer after the tutor dialogue. Ends the session for now (D4)."""
        sid = state["session_id"]
        out = diagnostic.diagnose(state["participant"], "TQ1", selected_answer, reasoning)
        da = _da_summary(out)
        first = state["tq1"]
        state["tq1_revised"] = {
            "selected_answer": selected_answer, "response": reasoning, **da,
            "answer_changed": selected_answer != first["selected_answer"],
            "explanation_changed": reasoning.strip() != (first["response"] or "").strip(),
        }
        self.store.log(sid, "DA", "tq1_revised_diagnosed", state["tq1_revised"])
        state["outcome"] = {"completed": "tutor_completed", "unresolved": "tutor_unresolved"}.get(
            state["fc"]["status"], "tutor_left_early")
        state["step"] = "DONE"
        self.store.log(sid, "ORCH", "session_end", {"outcome": state["outcome"]})
        return self._save(state)

    def send(self, state: dict, text: str) -> dict:
        """One student message to the tutor -> one tutor turn."""
        fc = feedback.send(self._fc_session(state), text)
        self._fc[state["session_id"]] = fc
        self._after_fc_turn(state, fc)
        return self._save(state)

    def _after_fc_turn(self, state: dict, fc: dict):
        self.store.log(state["session_id"], "FC", "fc_turn", fc["log"][-1])
        t = fc["tracked"]
        state["fc"] = {"status": fc["status"], "turns": t["turns"], "task": t["task"], "hint_level": t["hint_level"],
                       "concepts_established": t["concepts_established"],
                       "misconceptions_demonstrated": t["misconceptions_demonstrated"],
                       "outstanding_difficulties": t["outstanding_difficulties"],
                       "hints_given": t["hints_given"], "tracked": t, "dialogue": dialogue(fc)}
        if fc["done"]:     # the student still revises TQ1 (resubmit_tq1) before the session ends
            self.store.log(state["session_id"], "ORCH", "tutor_finished", {"status": fc["status"]})

    def last_tutor_message(self, state: dict) -> str:
        return state["fc"]["dialogue"][-1]["text"] if state.get("fc") else ""
