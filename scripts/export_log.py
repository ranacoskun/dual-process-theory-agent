"""Exports the student log (outputs/student_state.db) to files for analysis and educator review.

    python scripts/export_log.py

- outputs/log_sessions.csv     one row per session: answers, verdicts, MA labels, FC category, outcome
- outputs/log_events.csv       every agent step, in order (data as JSON)
- outputs/log_transcripts.json full tutor dialogues
"""
import json

import pandas as pd

from dpt_tutor import config
from dpt_tutor.report import session_row
from dpt_tutor.store import Store


if __name__ == "__main__":
    store = Store()
    sessions = store.sessions()
    pd.DataFrame([session_row(s, u) for s, u in store.sessions_with_time()]).to_csv(config.OUTPUT_DIR / "log_sessions.csv", index=False)
    store.events().to_csv(config.OUTPUT_DIR / "log_events.csv", index=False)
    transcripts = [{"session_id": s["session_id"], "participant": s["participant"], "fc_category": s["fc_category"],
                    "outcome": s["outcome"], "dialogue": (s.get("fc") or {}).get("dialogue", [])}
                   for s in sessions if s.get("fc")]
    (config.OUTPUT_DIR / "log_transcripts.json").write_text(
        json.dumps(transcripts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {len(sessions)} sessions to {config.OUTPUT_DIR}")
