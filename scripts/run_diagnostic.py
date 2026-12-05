"""Batch run of the Diagnostic Agent (replaces the notebook's "full run" + export cells).

    python scripts/run_diagnostic.py                 # SQ and TQ1, all answers
    python scripts/run_diagnostic.py --only TQ1 --limit 5
"""
import argparse
import time

import pandas as pd

from dpt_tutor import config
from dpt_tutor.agents import diagnostic
from dpt_tutor.data import load_sq, load_tq1


def run(df: pd.DataFrame, retries: int = 1) -> pd.DataFrame:
    rows = []
    for row in df.itertuples(index=False):
        for attempt in range(retries + 1):
            try:
                out = diagnostic.diagnose(row.student_id, row.question_id, row.selected_answer, row.response)
                rows.append(diagnostic.flatten(out))
                break
            except Exception as e:
                if attempt == retries:
                    # keep failed rows in the output instead of dropping them
                    rows.append({"student_id": row.student_id, "question_id": row.question_id,
                                 "selected_answer": row.selected_answer, "response": row.response,
                                 "error": str(e)})
                else:
                    time.sleep(2)
    out = pd.DataFrame(rows)
    print(f"{len(out)} rows, {out['error'].notna().sum()} errors")
    if "final_verdict" in out:
        print(out["final_verdict"].value_counts(dropna=False).to_dict())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["SQ", "TQ1"])
    p.add_argument("--limit", type=int, help="first N answers only (small test run)")
    args = p.parse_args()

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    for qid, loader in (("SQ", load_sq), ("TQ1", load_tq1)):
        if args.only and args.only != qid:
            continue
        df = loader()
        if args.limit:
            df = df.head(args.limit)
        path = config.OUTPUT_DIR / f"diagnostic_{qid}.csv"
        run(df).to_csv(path, index=False)
        print(f"Saved {path}")
