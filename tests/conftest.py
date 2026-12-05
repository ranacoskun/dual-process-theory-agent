import json
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


class FakeLLM:
    """Returns the queued replies in order and records the messages it was sent. No API calls."""

    def __init__(self, *replies):
        self.replies = [r if isinstance(r, str) else json.dumps(r) for r in replies]
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.replies.pop(0))


@pytest.fixture
def fake_llm(monkeypatch):
    def install(module, *replies):
        fake = FakeLLM(*replies)
        monkeypatch.setattr(module, "llm", fake)
        return fake
    return install
