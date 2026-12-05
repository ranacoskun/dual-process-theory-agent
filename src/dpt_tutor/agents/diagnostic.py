"""Diagnostic Agent

Diagnoses a student's answer to the screening question (SQ) or target question 1 (TQ1) as
CORRECT or NEEDS SUPPORT, with a check of each rubric element (present / missing + verbatim evidence).
"""
import re
from enum import Enum
from typing import List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from dpt_tutor import config
from dpt_tutor.llm import AcademicAIChat
from dpt_tutor.utils import parse_json

llm = AcademicAIChat(model=config.DA_MODEL, max_tokens=2000)

QUESTIONS_DIR = config.CONTENT_DIR / "questions"

# One entry per question. The prompt text comes from content/questions/; the rest is used by the code rules.
# - elements: the rubric elements the LLM must check one by one (taken from the prompt files)
# - correct_option: for multiple-choice questions; any other option can never be CORRECT
# - support_text: fixed explanation shown when the verdict is NEEDS SUPPORT (attached by code, not generated)
QUESTION_BANK = {
    "SQ": {
        "prompt": (QUESTIONS_DIR / "SQ.md").read_text(encoding="utf-8"),
        "elements": {
            "E1": "An electron undergoes a transition between discrete energy levels.",
            "E2": "The transition is from a higher to a lower energy level.",
            "E3": "A photon is emitted.",
            "E4": "The photon energy corresponds to the energy difference between the two levels.",
        },
        "correct_option": None,
        "support_text": (
            "A line in a discrete spectrum is produced when an electron moves from a higher energy level "
            "to a lower energy level. During this transition, the atom emits a photon. The energy of the "
            "photon is equal to the difference in energy between the two levels. Because atoms have only "
            "specific allowed energy levels, only specific photon energies - and therefore specific "
            "spectral lines - are produced."
        ),
    },
    "TQ1": {
        "prompt": (QUESTIONS_DIR / "TQ1.md").read_text(encoding="utf-8"),
        "elements": {
            "E1": "Spectral lines arise from transitions between pairs of energy levels.",
            "E2": "5 energy levels permit only 10 possible transitions, so at least 6 energy levels are required "
                  "for 11 spectral lines (formula not required; correct counting of transitions is equivalent).",
        },
        "correct_option": "6",
        "support_text": None,
    },
}


class Verdict(str, Enum):
    CORRECT = "CORRECT"
    NEEDS_SUPPORT = "NEEDS SUPPORT"


class ElementCheck(BaseModel):
    element_id: str = Field(description="Rubric element id, e.g. E1.")
    present: bool = Field(description="True only if the student expresses or clearly implies this element.")
    evidence: str = Field(description="Short verbatim quote from the student's response. Empty string if not present.")


class DiagnosticResult(BaseModel):
    verdict: Verdict
    elements: List[ElementCheck] = Field(description="One check per rubric element, in order.")
    justification: str = Field(description="One short sentence explaining the verdict.")


def build_system_prompt(question_id: str) -> str:
    q = QUESTION_BANK[question_id]
    element_lines = "\n".join(f"- {eid}: {text}" for eid, text in q["elements"].items())
    example_elements = ",\n    ".join(
        f'{{"element_id": "{eid}", "present": true, "evidence": "short verbatim quote"}}' for eid in q["elements"]
    )
    return f"""{q["prompt"]}

Rubric elements to check one by one:
{element_lines}

Return ONLY valid JSON in exactly this structure:

{{
  "verdict": "CORRECT" or "NEEDS SUPPORT",
  "elements": [
    {example_elements}
  ],
  "justification": "one short sentence"
}}

- Include every element id listed above exactly once, in that order.
- "evidence" must be copied verbatim from the student's response; use "" when the element is not present.
- CORRECT requires every element to be present.
- Do not include Markdown code fences or any text outside the JSON object.
"""


def build_user_message(question_id: str, selected_answer: Optional[str], response: Optional[str]) -> str:
    text = response.strip() if response and response.strip() else "[No response provided]"
    if QUESTION_BANK[question_id]["correct_option"] is not None:
        return f"Selected answer: {selected_answer}\nStudent explanation: {text}"
    return f"Student response: {text}"


class DAState(TypedDict):
    student_id: str
    question_id: str                       # "SQ" or "TQ1"
    selected_answer: Optional[str]         # multiple-choice option (TQ1), None for SQ
    response: Optional[str]                # free-text answer / explanation
    llm_result: Optional[DiagnosticResult]
    final_verdict: Optional[str]
    override_reason: Optional[str]
    evidence_flags: Optional[str]
    support_text: Optional[str]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def diagnose_node(state: DAState):
    qid = state["question_id"]
    messages = [
        {"role": "system", "content": build_system_prompt(qid)},
        {"role": "user", "content": build_user_message(qid, state["selected_answer"], state["response"])},
    ]
    raw = llm.invoke(messages).content
    result = DiagnosticResult.model_validate_json(parse_json(raw))

    expected = list(QUESTION_BANK[qid]["elements"])
    returned = [e.element_id for e in result.elements]
    if sorted(returned) != sorted(expected):
        raise ValueError(f"Element ids {returned} do not match rubric {expected}")

    return {"llm_result": result}


def apply_rules_node(state: DAState):
    """Deterministic checks, so the final verdict never depends on the LLM alone."""
    q = QUESTION_BANK[state["question_id"]]
    result = state["llm_result"]
    verdict = result.verdict.value
    reasons = []

    # Rule 1: wrong multiple-choice option can never be CORRECT
    if q["correct_option"] is not None and str(state["selected_answer"]).strip() != q["correct_option"]:
        if verdict == Verdict.CORRECT.value:
            reasons.append(f"selected option is not {q['correct_option']}")
        verdict = Verdict.NEEDS_SUPPORT.value

    # Rule 2: CORRECT requires all elements present
    missing = [e.element_id for e in result.elements if not e.present]
    if verdict == Verdict.CORRECT.value and missing:
        reasons.append(f"missing elements {missing}")
        verdict = Verdict.NEEDS_SUPPORT.value

    # Rule 3: evidence must be verbatim
    response = _norm(state["response"])
    not_verbatim = [e.element_id for e in result.elements if e.evidence and _norm(e.evidence) not in response]

    return {
        "final_verdict": verdict,
        "override_reason": "; ".join(reasons) or None,
        "evidence_flags": f"not verbatim: {not_verbatim}" if not_verbatim else None,
        # Rule 4: fixed support text
        "support_text": q["support_text"] if verdict == Verdict.NEEDS_SUPPORT.value else None,
    }


graph = StateGraph(DAState)
graph.add_node("diagnose", diagnose_node)
graph.add_node("apply_rules", apply_rules_node)
graph.add_edge(START, "diagnose")
graph.add_edge("diagnose", "apply_rules")
graph.add_edge("apply_rules", END)
app = graph.compile()


def diagnose(student_id, question_id: str, selected_answer: Optional[str], response: Optional[str]) -> DAState:
    """Run the DA on one answer and return the final state."""
    return app.invoke({
        "student_id": str(student_id), "question_id": question_id,
        "selected_answer": selected_answer, "response": response,
        "llm_result": None, "final_verdict": None, "override_reason": None,
        "evidence_flags": None, "support_text": None,
    })


def flatten(out: DAState) -> dict:
    """One CSV row per answer (same columns as the notebook export)."""
    r: DiagnosticResult = out["llm_result"]
    flat = {
        "student_id": out["student_id"],
        "question_id": out["question_id"],
        "selected_answer": out["selected_answer"],
        "response": out["response"],
        "llm_verdict": r.verdict.value,
        "final_verdict": out["final_verdict"],
        "override_reason": out["override_reason"],
        "missing_elements": ",".join(e.element_id for e in r.elements if not e.present),
        "justification": r.justification,
        "evidence_flags": out["evidence_flags"],
        "support_text": out["support_text"],
        "error": None,
    }
    for e in r.elements:
        flat[f"{e.element_id}_present"] = e.present
        flat[f"{e.element_id}_evidence"] = e.evidence
    return flat
