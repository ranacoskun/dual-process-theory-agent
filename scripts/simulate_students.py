"""Simulated students for the Feedback Agent (educator validation, Iteration 1).

    python scripts/simulate_students.py --per-category 1
    python scripts/simulate_students.py --ma-file outputs/misconception_TQ1.csv

MA labels come from the reference GPT-5 xlsx by default. Writes outputs/fc_turns.csv and outputs/fc_transcripts.json.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from langchain_core.messages import HumanMessage

from dpt_tutor import config
from dpt_tutor.agents.feedback import fc_category, run_simulations
from dpt_tutor.data import load_tq1
from dpt_tutor.utils import text_of


def load_students(ma_path: Path) -> pd.DataFrame:
    """Joins MA labels with the TQ1 answers and maps them to FC categories."""
    ma = pd.read_csv(ma_path) if ma_path.suffix == ".csv" else pd.read_excel(ma_path, sheet_name=0)
    ma["student_id"] = ma["student_id"].astype(int)
    labels = ma.groupby("student_id")["category"].apply(list)   # one or more labels per student

    ans = load_tq1()
    df = pd.DataFrame({"student_id": ans["student_id"], "tq1_answer": ans["selected_answer"],
                       "tq1_reasoning": ans["response"]})
    df["ma_labels"] = df["student_id"].map(labels)
    missing = df["ma_labels"].isna().sum()
    if missing:
        print(f"{missing} students have no MA label and are skipped")
    df = df.dropna(subset=["ma_labels"])
    df["fc_category"] = df["ma_labels"].map(fc_category)
    return df


def export(sessions: list, prefix: str = "fc"):
    turns = pd.DataFrame([row for s in sessions for row in s["log"]])
    turns.to_csv(config.OUTPUT_DIR / f"{prefix}_turns.csv", index=False)
    transcripts = [{
        "student_id": s["student_id"], "fc_category": s["fc_category"], "status": s["status"],
        "tq1_answer": s["tq1_answer"], "tq1_reasoning": s["tq1_reasoning"],
        "dialogue": [{"role": "student" if isinstance(m, HumanMessage) else "tutor", "text": text_of(m)}
                     for m in s["history"]],
    } for s in sessions]
    (config.OUTPUT_DIR / f"{prefix}_transcripts.json").write_text(
        json.dumps(transcripts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {prefix}_turns.csv ({len(turns)} turns) and {prefix}_transcripts.json ({len(sessions)} sessions)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ma-file", type=Path, default=config.MA_REFERENCE_FILE)
    p.add_argument("--per-category", type=int, default=1)
    args = p.parse_args()

    students = load_students(args.ma_file)
    print(students["fc_category"].value_counts(dropna=False).to_dict())   # None = CORRECT, no FC session
    fc_df = students[students["fc_category"].notna()].reset_index(drop=True)
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    sessions = run_simulations(fc_df, n_per_category=args.per_category)
    if sessions:
        export(sessions)
