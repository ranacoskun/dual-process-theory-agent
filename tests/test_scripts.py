import pandas as pd

from dpt_tutor import config


def test_load_students_reproduces_notebook_counts():
    """The FC notebook printed these counts for the GPT-5 reference labels."""
    from simulate_students import load_students
    counts = load_students(config.MA_REFERENCE_FILE)["fc_category"].fillna("skip").value_counts().to_dict()
    assert counts == {"M1": 95, "OTHERS": 87, "NO EXPLANATION": 63, "skip": 49, "M2": 6}


def test_compare_ma_against_itself_is_perfect():
    from compare_ma import compare
    ref = pd.read_excel(config.MA_REFERENCE_FILE, sheet_name=0)
    out = compare(ref, ref)
    assert len(out) > 290 and out["exact_match"].all()


def test_da_context_from_csv_row():
    from run_misconception import da_context_from_row
    row = {"final_verdict": "NEEDS SUPPORT", "E1_present": True, "E1_evidence": "pairs",
           "E2_present": False, "E2_evidence": float("nan")}
    ctx = da_context_from_row(row)
    assert [e["evidence"] for e in ctx["elements"]] == ["pairs", ""]
