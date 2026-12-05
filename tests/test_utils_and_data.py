from dpt_tutor import config, llm
from dpt_tutor.data import load_sq, load_tq1
from dpt_tutor.utils import clean_text, parse_json, read_md_table


def test_parse_json_strips_fences_and_text():
    assert parse_json('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert parse_json('Sure! {"a": {"b": 2}} done') == '{"a": {"b": 2}}'


def test_read_md_table_keeps_pipe_inside_last_column(tmp_path):
    f = tmp_path / "t.md"
    f.write_text("| A | B |\n|---|---|\n| 6 | x | y |\n| 5 |\n", encoding="utf-8")
    df = read_md_table(f)
    assert df.values.tolist() == [["6", "x | y"], ["5", ""]]


def test_clean_text():
    assert clean_text("a<br>b \\* c\n  d") == "a b * c d"


def test_answer_files_load():
    sq, tq1 = load_sq(), load_tq1()
    assert len(sq) == 25 and sq["student_id"].iloc[0] == "S01"
    assert len(tq1) == 300 and tq1["student_id"].tolist()[:3] == [1, 2, 3]
    assert tq1["selected_answer"].iloc[0] == "11"


def test_to_academic_moves_system_prompt_into_first_user_message():
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
            {"role": "assistant", "content": "A"}, {"role": "user", "content": "U2"}, {"role": "user", "content": "U3"}]
    out = llm.to_academic(msgs)
    assert out == [{"role": "user", "content": "[Instructions: S]\n\nU"},
                   {"role": "assistant", "content": "A"},
                   {"role": "user", "content": "U2\n\nU3"}]


def test_missing_credentials_give_clear_error(monkeypatch):
    monkeypatch.setattr(config, "ACADEMIC_AI_CLIENT_ID", "")
    import pytest
    with pytest.raises(RuntimeError, match="credentials missing"):
        llm.AcademicAIChat().invoke([{"role": "user", "content": "hi"}])
