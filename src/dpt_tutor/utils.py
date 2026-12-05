"""Helpers that were duplicated across the notebooks."""
import re
from pathlib import Path

import pandas as pd


def parse_json(text: str) -> str:
    """Strip Markdown fences and return the outermost {...} block."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).removesuffix("```").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


def text_of(msg) -> str:
    c = msg.content
    if isinstance(c, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return c or ""


def read_md_table(path: Path) -> pd.DataFrame:
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip().startswith("|")]
    header = [h.strip() for h in lines[0].strip("|").split("|")]
    rows = []
    for line in lines[2:]:  # skip header and --- separator
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) > len(header):  # a "|" inside the text
            parts = parts[: len(header) - 1] + [" | ".join(parts[len(header) - 1:])]
        parts += [""] * (len(header) - len(parts))
        rows.append(parts)
    return pd.DataFrame(rows, columns=header)


def clean_text(s: str) -> str:
    s = re.sub(r"<br\s*/?>", " ", s or "")
    s = s.replace("\\*", "*").replace("\\_", "_")
    return re.sub(r"\s+", " ", s).strip()
