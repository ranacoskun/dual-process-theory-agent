"""Batch run of the Misconception Agent on TQ1 answers.

    python scripts/run_misconception.py                # notebook behaviour: raw answers, all students
    python scripts/run_misconception.py --with-da      # D1: only DA = NEEDS SUPPORT, with the DA result as context
                                                       #     (needs outputs/diagnostic_TQ1.csv from run_diagnostic.py)
    python scripts/run_misconception.py --limit 10

Writes outputs/misconception_TQ1[_with_da].csv (one row per category, same columns as the reference xlsx).
Compare with the earlier GPT-5 run:  python scripts/compare_ma.py outputs/misconception_TQ1.csv
"""
import argparse
import time

import pandas as pd

from dpt_tutor import config
from dpt_tutor.agents import misconception
from dpt_tutor.data import load_tq1


def da_context_from_row(r) -> dict:
    """Rebuilds the DA result from a row of diagnostic_TQ1.csv."""
    from dpt_tutor.agents.diagnostic import QUESTION_BANK
    elements = []
    for eid, text in QUESTION_BANK["TQ1"]["elements"].items():
        present = bool(r[f"{eid}_present"])
        evidence = r[f"{eid}_evidence"] if isinstance(r[f"{eid}_evidence"], str) else ""
        elements.append({"element_id": eid, "text": text, "present": present, "evidence": evidence})
    return {"final_verdict": r["final_verdict"], "elements": elements}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--with-da", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()

    df = load_tq1()
    da_by_id = {}
    if args.with_da:
        da = pd.read_csv(config.OUTPUT_DIR / "diagnostic_TQ1.csv")
        da = da[da["error"].isna()]
        skipped = (da["final_verdict"] == "CORRECT").sum()
        da = da[da["final_verdict"] == "NEEDS SUPPORT"]
        da_by_id = {int(r["student_id"]): da_context_from_row(r) for _, r in da.iterrows()}
        df = df[df["student_id"].isin(da_by_id)]
        print(f"{len(df)} students with NEEDS SUPPORT go to the MA ({skipped} CORRECT skipped)")
    if args.limit:
        df = df.head(args.limit)

    all_rows, errors = [], []
    for row in df.itertuples(index=False):
        for attempt in range(2):
            try:
                result = misconception.classify(row.student_id, row.selected_answer, row.response,
                                                da_by_id.get(row.student_id))
                all_rows.extend(misconception.to_rows(row.student_id, row.selected_answer, result))
                break
            except Exception as e:
                if attempt == 1:
                    errors.append({"student_id": row.student_id, "error": str(e)})
                else:
                    time.sleep(2)

    results = pd.DataFrame(all_rows)
    print(f"Classified {results['student_id'].nunique() if len(results) else 0} students, "
          f"{len(results)} category assignments")
    if errors:
        print(f"{len(errors)} rows failed after retry:", errors)

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    path = config.OUTPUT_DIR / ("misconception_TQ1_with_da.csv" if args.with_da else "misconception_TQ1.csv")
    results.to_csv(path, index=False)
    print(f"Saved {path}")
