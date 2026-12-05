import pytest

from dpt_tutor.agents import diagnostic as da


def reply(verdict, present, evidence=None):
    evidence = evidence or [""] * len(present)
    return {"verdict": verdict, "justification": "j",
            "elements": [{"element_id": f"E{i + 1}", "present": p, "evidence": e}
                         for i, (p, e) in enumerate(zip(present, evidence))]}


def test_correct_tq1(fake_llm):
    fake_llm(da, reply("CORRECT", [True, True], ["pairs of levels", "10 transitions"]))
    out = da.diagnose(1, "TQ1", "6", "pairs of levels; 5 levels give 10 transitions, so 6")
    assert out["final_verdict"] == "CORRECT" and out["override_reason"] is None
    assert out["evidence_flags"] is None and out["support_text"] is None


def test_wrong_option_is_never_correct(fake_llm):
    fake_llm(da, reply("CORRECT", [True, True]))
    out = da.diagnose(1, "TQ1", "11", "whatever")
    assert out["final_verdict"] == "NEEDS SUPPORT"
    assert "selected option is not 6" in out["override_reason"]


def test_missing_element_overrides_correct(fake_llm):
    fake_llm(da, reply("CORRECT", [True, False, True, True]))
    out = da.diagnose("S01", "SQ", None, "text")
    assert out["final_verdict"] == "NEEDS SUPPORT"
    assert "E2" in out["override_reason"]
    assert out["support_text"].startswith("A line in a discrete spectrum")


def test_non_verbatim_evidence_is_flagged(fake_llm):
    fake_llm(da, reply("NEEDS SUPPORT", [True, False, False, False], ["electron jumps", "", "", ""]))
    out = da.diagnose("S02", "SQ", None, "the electron moves down")
    assert out["evidence_flags"] == "not verbatim: ['E1']"


def test_element_mismatch_raises(fake_llm):
    fake_llm(da, reply("CORRECT", [True]))
    with pytest.raises(ValueError, match="do not match rubric"):
        da.diagnose(1, "TQ1", "6", "x")


def test_flatten_and_prompt(fake_llm):
    fake = fake_llm(da, "```json\n" + __import__("json").dumps(reply("NEEDS SUPPORT", [True, False], ["x", ""])) + "\n```")
    row = da.flatten(da.diagnose(7, "TQ1", "5", "x y"))
    assert row["missing_elements"] == "E2" and row["E1_evidence"] == "x"
    system, user = fake.calls[0]
    assert "Rubric elements to check one by one" in system["content"]
    assert user["content"] == "Selected answer: 5\nStudent explanation: x y"
