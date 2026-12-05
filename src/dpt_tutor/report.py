"""Layer 3 (no LLM yet): per-session rows and class-level counts from the student log."""
import datetime
from collections import Counter

from dpt_tutor.agents.feedback import ma_code


def _minutes(s: dict, end: str = None) -> float | None:
    if not end:
        return None
    t0, t1 = datetime.datetime.fromisoformat(s["created_at"]), datetime.datetime.fromisoformat(end)
    return round((t1 - t0).total_seconds() / 60, 1)


def session_row(s: dict, updated_at: str = None) -> dict:
    sq, tq1, rev, fc = s.get("sq") or {}, s.get("tq1") or {}, s.get("tq1_revised") or {}, s.get("fc") or {}
    return {
        "session_id": s["session_id"], "participant": s["participant"], "created_at": s["created_at"],
        "minutes": _minutes(s, updated_at), "step": s["step"], "outcome": s["outcome"],
        "sq_response": sq.get("response"), "sq_verdict": sq.get("verdict"),
        "sq_missing": ",".join(sq.get("missing_elements") or []),
        "tq1_answer": tq1.get("selected_answer"), "tq1_reasoning": tq1.get("response"),
        "tq1_verdict": tq1.get("verdict"), "tq1_missing": ",".join(tq1.get("missing_elements") or []),
        "ma_labels": ", ".join(ma_code(l) for l in (s.get("ma") or {}).get("labels") or []),
        "fc_category": s["fc_category"], "da_ma_disagreement": s["da_ma_disagreement"],
        "fc_status": fc.get("status"), "fc_turns": fc.get("turns"), "fc_last_task": fc.get("task"),
        "tq1_revised_answer": rev.get("selected_answer"), "tq1_revised_reasoning": rev.get("response"),
        "tq1_revised_verdict": rev.get("verdict"), "answer_changed": rev.get("answer_changed"),
        "explanation_changed": rev.get("explanation_changed"),
    }


def class_summary(rows: list) -> dict:
    """Counts for the educator page. rows = session_row(...) dicts."""
    def count(key, filt=lambda r: True):
        return dict(Counter(r[key] for r in rows if filt(r) and r[key] is not None).most_common())

    labels = Counter(l for r in rows for l in r["ma_labels"].split(", ") if l)
    revised = [r for r in rows if r["tq1_revised_verdict"]]
    tutored = [r for r in rows if r["fc_turns"]]
    return {
        "sessions": len(rows),
        "finished": sum(r["step"] == "DONE" for r in rows),
        "outcome": count("outcome"),
        "sq_verdict": count("sq_verdict"),
        "tq1_verdict": count("tq1_verdict"),
        "misconceptions": dict(labels.most_common()),
        "fc_category": count("fc_category"),
        "da_ma_disagreements": sum(bool(r["da_ma_disagreement"]) for r in rows),
        "avg_tutor_turns": round(sum(r["fc_turns"] for r in tutored) / len(tutored), 1) if tutored else None,
        "revised": len(revised),
        "revised_answer_changed": sum(bool(r["answer_changed"]) for r in revised),
        "revised_correct": sum(r["tq1_revised_verdict"] == "CORRECT" for r in revised),
    }
