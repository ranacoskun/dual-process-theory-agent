import json
from types import SimpleNamespace

from dpt_tutor.agents import diagnostic as da, feedback as fc, misconception as ma
from dpt_tutor.orchestrator import Orchestrator
from dpt_tutor.store import Store

from test_feedback import turn


def da_reply(verdict, n, present=False):
    return {"verdict": verdict, "justification": "j",
            "elements": [{"element_id": f"E{i + 1}", "present": present, "evidence": ""} for i in range(n)]}


def ma_reply(*codes):
    return {"assignments": [{"category": c, "evidence": "e", "justification": "j"} for c in codes]}


def make(tmp_path):
    return Orchestrator(Store(tmp_path / "s.db"))


def test_tq1_correct_ends_without_ma_or_fc(fake_llm, tmp_path):
    fake_llm(da, da_reply("CORRECT", 4, True), da_reply("CORRECT", 2, True))
    ma_fake, fc_fake = fake_llm(ma), fake_llm(fc)
    o = make(tmp_path)
    s = o.submit_sq(o.start("P01"), "electron drops, photon, energy difference")
    assert s["sq"]["verdict"] == "CORRECT" and s["sq"]["support_text"] is None and s["step"] == "TQ1"
    s = o.submit_tq1(s, "6", "pairs")
    assert s["step"] == "DONE" and s["outcome"] == "tq1_correct"
    assert ma_fake.calls == [] and fc_fake.calls == []
    assert o.store.events()["event"].tolist() == ["session_started", "sq_diagnosed", "tq1_diagnosed", "session_end"]


def test_needs_support_runs_ma_with_da_context_then_tutor(fake_llm, tmp_path):
    fake_llm(da, da_reply("NEEDS SUPPORT", 4), da_reply("NEEDS SUPPORT", 2))
    ma_fake = fake_llm(ma, ma_reply("C1"))
    fake_llm(fc, turn("Task B ..."), turn("Good. Task C ...", task="C"))
    o = make(tmp_path)
    s = o.submit_sq(o.start("P02"), "light")
    assert s["sq"]["support_text"]                        # explanation shown, flow continues
    s = o.submit_tq1(s, "11", "11 lines so 11 levels")
    assert "Diagnostic agent result" in ma_fake.calls[0][1].content
    assert s["ma"]["labels"][0].startswith("C1") and s["fc_category"] == "M1"
    assert s["da_ma_disagreement"] is False
    assert s["step"] == "TUTOR" and o.last_tutor_message(s) == "Task B ..."
    s = o.send(s, "E = hf")
    assert s["fc"]["task"] == "C" and s["fc"]["turns"] == 2
    assert [m["role"] for m in s["fc"]["dialogue"]] == ["tutor", "student", "tutor"]
    # the stored state is the same and JSON-serialisable
    assert o.store.load_session(s["session_id"]) == json.loads(json.dumps(s))


def test_disagreement_da_decides(fake_llm, tmp_path):
    fake_llm(da, da_reply("NEEDS SUPPORT", 2))
    fake_llm(ma, ma_reply("CORRECT EXPLANATION"))
    fake_llm(fc, turn())
    o = make(tmp_path)
    s = o.submit_tq1(o.start("P03"), "6", "n choose 2")
    assert s["da_ma_disagreement"] is True and s["fc_category"] == "OTHERS" and s["step"] == "TUTOR"
    assert "da_ma_disagreement" in o.store.events()["event"].tolist()


def test_tutor_completion_then_resubmit_ends_session(fake_llm, tmp_path):
    fake_llm(da, da_reply("NEEDS SUPPORT", 2), da_reply("CORRECT", 2, True))
    fake_llm(ma, ma_reply("NO EXPLANATION"))
    fake_llm(fc, turn(task="B"), turn(task="C"), turn(task="D"), turn("Well done.", task="D", complete=True))
    o = make(tmp_path)
    s = o.submit_tq1(o.start("P04"), "8", "")
    for msg in ("a", "b", "c"):
        s = o.send(s, msg)
    assert s["fc"]["status"] == "completed" and s["step"] == "TUTOR"     # student still revises TQ1
    s = o.resubmit_tq1(s, "6", "pairs of levels")
    assert s["step"] == "DONE" and s["outcome"] == "tutor_completed"
    r = s["tq1_revised"]
    assert r["verdict"] == "CORRECT" and r["answer_changed"] and r["explanation_changed"]
    assert o.store.events()["event"].tolist()[-3:] == ["tutor_finished", "tq1_revised_diagnosed", "session_end"]


def test_resubmit_during_dialogue_and_resume_after_restart(fake_llm, tmp_path):
    fake_llm(da, da_reply("NEEDS SUPPORT", 2), da_reply("NEEDS SUPPORT", 2))
    fake_llm(ma, ma_reply("C1"))
    fc_fake = fake_llm(fc, turn("Task B"), turn("Check your units."))
    o = make(tmp_path)
    s = o.submit_tq1(o.start("P06"), "11", "11 lines")
    o2 = Orchestrator(o.store)                       # new process: no live FC session in memory
    s = o2.resume("P06")
    s = o2.send(s, "E = h/lambda")
    assert [m["text"] for m in s["fc"]["dialogue"]] == ["Task B", "E = h/lambda", "Check your units."]
    assert fc_fake.calls[-1][1].content == "Task B"   # history was rebuilt for the tutor
    s = o2.resubmit_tq1(s, "11", "11 lines")
    assert s["outcome"] == "tutor_left_early" and not s["tq1_revised"]["answer_changed"]
    assert o2.resume("P06")["step"] == "DONE" and o2.resume("nobody") is None


def test_export_session_row(fake_llm, tmp_path):
    from dpt_tutor.report import session_row
    fake_llm(da, da_reply("CORRECT", 2, True))
    o = make(tmp_path)
    s = o.submit_tq1(o.start("P05"), "6", "pairs")
    row = session_row(s)
    assert row["tq1_verdict"] == "CORRECT" and row["outcome"] == "tq1_correct" and row["sq_verdict"] is None
