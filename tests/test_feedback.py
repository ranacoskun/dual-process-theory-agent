from types import SimpleNamespace

import pytest

from dpt_tutor import config
from dpt_tutor.agents import feedback as fc


def turn(message="What formula would you use?", task="B", hint_level=0, complete=False):
    return {"message": message, "task": task, "subgoal": "s", "hint_level": hint_level,
            "concepts_established": [], "misconceptions_demonstrated": [], "outstanding_difficulties": [],
            "hint_given": "", "answer_revealed_on_request": False, "session_complete": complete}


ROW = SimpleNamespace(student_id=74, fc_category="M1", tq1_answer="11", tq1_reasoning="11 lines")


def test_fc_category_mapping_and_priority():
    assert fc.fc_category(["C1 Associating each line ..."]) == "M1"
    assert fc.fc_category(["C3", "C2"]) == "M2"
    assert fc.fc_category(["C4", "NO EXPLANATION"]) == "OTHERS"
    assert fc.fc_category(["CORRECT EXPLANATION"]) is None
    assert fc.fc_category(["CORRECT EXPLANATION", "C5"]) == "OTHERS"


def test_safe_eval_only_arithmetic():
    assert fc.safe_eval("6.62e-34*3.0e8/(410.2e-9)/1.6e-19") == pytest.approx(3.0258, rel=1e-3)
    assert fc.safe_eval("2^3 × 2") == 16
    with pytest.raises(ValueError):
        fc.safe_eval("__import__('os')")


def test_calc_from_text_evaluates_student_expressions_as_written():
    found = fc.calc_from_text("I get 6.62e-34*3e8/410.2e-9 and E=hf")
    assert len(found) == 1 and found[0][1] == pytest.approx(4.8415e-19, rel=1e-3)
    assert fc.calc_from_text("the answer is 6") == []


def test_leak_guard():
    assert fc.find_leaks("Use E = hf here", "B", "", [], 0, False) == ["formula E = hf"]
    assert fc.find_leaks("Use E = hf here", "B", "E=hf", [], 0, False) == []          # student said it
    assert fc.find_leaks("Use E = hf here", "B", "", [], 4, False) == []              # hint level 4
    assert fc.find_leaks("that is 3.03 eV", "B", "", [3.025], 0, False) == []         # student's own result
    assert fc.find_leaks("compare E6 - E2", "C", "", [], 1, False) == ["transition E6 - E2"]
    assert fc.find_leaks("compare E6 - E2", "B", "", [], 1, False) == []              # other task


def test_session_with_leak_rewrite(fake_llm):
    fake = fake_llm(fc, turn(), turn("Try E = hf"), turn("Which relation links energy and frequency?"))
    s = fc.start_session(ROW)
    assert s["status"] == "in progress" and s["tracked"]["turns"] == 1
    s = fc.send(s, "no idea")
    assert fc.last_message(s) == "Which relation links energy and frequency?"
    assert s["log"][-1]["regenerations"] == 1 and s["log"][-1]["flags"] is None
    assert "REVISION NEEDED" in fake.calls[-1][-1].content


def test_task_jump_is_ignored_and_max_turns_stops(fake_llm, monkeypatch):
    monkeypatch.setattr(config, "FC_MAX_TURNS", 2)
    fake_llm(fc, turn(), turn(task="D"))
    s = fc.start_session(ROW)
    s = fc.send(s, "hm")
    assert s["tracked"]["task"] == "B"
    assert "task jump B->D ignored" in s["log"][-1]["flags"]
    assert s["status"] == "unresolved" and s["done"]


def test_calculator_results_are_given_to_the_tutor(fake_llm):
    fake = fake_llm(fc, turn(), turn("Check your units."))
    s = fc.start_session(ROW)
    fc.send(s, "6.62e-34*3e8/410.2e-9")
    assert "CALCULATOR RESULTS" in fake.calls[-1][-1].content


def test_completion_only_in_task_d(fake_llm):
    fake_llm(fc, turn(task="B", complete=True))
    assert fc.start_session(ROW)["status"] == "in progress"
