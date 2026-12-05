import pytest

from dpt_tutor.agents import misconception as ma

DA_RESULT = {"final_verdict": "NEEDS SUPPORT", "elements": [
    {"element_id": "E1", "text": "Spectral lines arise from transitions between pairs of energy levels.",
     "present": False, "evidence": ""},
    {"element_id": "E2", "text": "...", "present": False, "evidence": ""}]}


def test_user_message_without_da_is_the_notebook_format():
    assert ma.build_user_message("11", " 11 lines ") == "Selected answer: 11\nReasoning: 11 lines"
    assert ma.build_user_message("6", "") == "Selected answer: 6\nReasoning: [No reasoning provided]"


def test_user_message_with_da_keeps_student_words():
    msg = ma.build_user_message("11", "11 lines so 11 levels", DA_RESULT)
    assert msg.startswith("Selected answer: 11\nReasoning: 11 lines so 11 levels\n\nDiagnostic agent result")
    assert "E1 (Spectral lines arise from transitions between pairs of energy levels.): missing" in msg


def test_labels_accept_codes_and_full_names():
    assert ma.to_label("C1") is ma.CategoryLabel.C1
    assert ma.to_label(ma.CategoryLabel.C6.value) is ma.CategoryLabel.C6
    assert ma.to_label("no explanation") is ma.CategoryLabel.NO_EXPLANATION
    with pytest.raises(ValueError):
        ma.to_label("C9")


def test_classify_parses_and_retries_once(fake_llm):
    good = {"assignments": [{"category": "C1", "evidence": "11 lines", "justification": "j"},
                            {"category": "C2 Equating the energies of spectral lines and those of the energy levels in the source",
                             "evidence": "e", "justification": "j"}]}
    fake = fake_llm(ma, "not json", good)
    result = ma.classify(1, "11", "11 lines", DA_RESULT)
    rows = ma.to_rows(1, "11", result)
    assert [r["category"][:2] for r in rows] == ["C1", "C2"]
    assert len(fake.calls) == 2
    assert "Allowed category labels" in fake.calls[0][0].content
    assert "Diagnostic agent result" in fake.calls[0][1].content


def test_da_context_from_state(fake_llm):
    from dpt_tutor.agents import diagnostic as da
    fake_llm(da, {"verdict": "NEEDS SUPPORT", "justification": "j", "elements": [
        {"element_id": "E1", "present": True, "evidence": "pairs"},
        {"element_id": "E2", "present": False, "evidence": ""}]})
    ctx = ma.da_context_from_state(da.diagnose(3, "TQ1", "5", "pairs of levels"))
    assert ctx["final_verdict"] == "NEEDS SUPPORT"
    assert ctx["elements"][0] == {"element_id": "E1", "text": da.QUESTION_BANK["TQ1"]["elements"]["E1"],
                                  "present": True, "evidence": "pairs"}
