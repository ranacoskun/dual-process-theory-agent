"""Agreement between an MA run and the reference GPT-5 run (students_answers_classification_gpt5_v3.xlsx).

    python scripts/compare_ma.py outputs/misconception_TQ1.csv

Compares per student the set of category codes (C1..C6, OTHER, NO EXPLANATION, CORRECT EXPLANATION),
only for students present in both files.
"""
import sys

import pandas as pd

from dpt_tutor import config
from dpt_tutor.agents.feedback import ma_code


def label_sets(df: pd.DataFrame) -> pd.Series:
    df = df.dropna(subset=["category"])
    return df.groupby(df["student_id"].astype(int))["category"].apply(lambda s: frozenset(ma_code(x) for x in s))


def compare(new: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    a, b = label_sets(new), label_sets(ref)
    ids = a.index.intersection(b.index)
    out = pd.DataFrame({"new": a[ids], "reference": b[ids]})
    out["exact_match"] = out["new"] == out["reference"]
    out["overlap"] = [bool(x & y) for x, y in zip(out["new"], out["reference"])]
    return out


if __name__ == "__main__":
    new = pd.read_csv(sys.argv[1])
    ref = pd.read_excel(config.MA_REFERENCE_FILE, sheet_name=0)
    out = compare(new, ref)
    print(f"{len(out)} students compared")
    print(f"Exact label-set match: {out['exact_match'].mean():.1%}")
    print(f"At least one shared label: {out['overlap'].mean():.1%}")
    codes = sorted({c for s in out["new"] for c in s} | {c for s in out["reference"] for c in s})
    per = pd.DataFrame({
        "reference": [sum(c in s for s in out["reference"]) for c in codes],
        "new": [sum(c in s for s in out["new"]) for c in codes],
    }, index=codes)
    print(per)
    diff_path = config.OUTPUT_DIR / "compare_ma_disagreements.csv"
    out[~out["exact_match"]].map(lambda s: ", ".join(sorted(s)) if isinstance(s, frozenset) else s).to_csv(diff_path)
    print(f"Disagreements saved to {diff_path}")
