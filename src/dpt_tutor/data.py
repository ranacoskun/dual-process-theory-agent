"""Loaders for the student answer files (from the diagnostic notebook)."""
from pathlib import Path

import pandas as pd

from dpt_tutor import config
from dpt_tutor.utils import clean_text, read_md_table


def load_sq(path: Path = config.SQ_ANSWERS_FILE) -> pd.DataFrame:
    raw = read_md_table(path)
    return pd.DataFrame({
        "student_id": raw.iloc[:, 0],
        "question_id": "SQ",
        "selected_answer": None,
        "response": raw.iloc[:, 1].map(clean_text),
    })


def load_tq1(path: Path = config.TQ1_ANSWERS_FILE) -> pd.DataFrame:
    """student_id is the row number 1..N, the same ids the MA reference xlsx uses."""
    raw = read_md_table(path)
    return pd.DataFrame({
        "student_id": range(1, len(raw) + 1),
        "question_id": "TQ1",
        "selected_answer": raw.iloc[:, 0].str.strip(),
        "response": raw.iloc[:, 1].map(clean_text),
    })
