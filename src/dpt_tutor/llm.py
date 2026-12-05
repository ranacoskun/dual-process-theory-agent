"""AcademicAI client, taken from the feedback notebook. Used by all agents."""
import time

import requests
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from dpt_tutor import config

_ROLE = {SystemMessage: "system", HumanMessage: "user", AIMessage: "assistant"}


def to_academic(messages: list) -> list:
    """AcademicAI accepts only user/assistant roles: the system prompt goes into the first user message."""
    system, rest = [], []
    for m in messages:
        role = m["role"] if isinstance(m, dict) else _ROLE.get(type(m))
        text = m["content"] if isinstance(m, dict) else m.content
        if role is None or not text:          # ToolMessage etc. - not supported
            continue
        if role == "system" and not rest:
            system.append(text)
        else:
            rest.append({"role": "user" if role == "system" else role, "content": text})
    if system:
        rest.insert(0, {"role": "user", "content": "[Instructions: " + "\n\n".join(system) + "]"})
    merged = []
    for m in rest:
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] += "\n\n" + m["content"]
        else:
            merged.append(dict(m))
    return merged


class AcademicAIChat:
    """Stand-in for ChatOpenAI: .invoke(messages) -> AIMessage. No tool calling."""

    def __init__(self, model=None, temperature=0, max_tokens=4000, timeout=120, retries=3):
        self.model = model or config.ACADEMIC_AI_MODEL
        self.temperature, self.max_tokens = temperature, max_tokens
        self.timeout, self.retries = timeout, retries

    def invoke(self, messages) -> AIMessage:
        if not (config.ACADEMIC_AI_CLIENT_ID and config.ACADEMIC_AI_CLIENT_SECRET):
            raise RuntimeError("AcademicAI credentials missing: copy .env.example to .env and fill them in.")
        payload = {"model": self.model, "messages": to_academic(messages),
                   "temperature": self.temperature, "maxTokens": self.max_tokens}
        headers = {"X-Client-ID": config.ACADEMIC_AI_CLIENT_ID,
                   "X-Client-Secret": config.ACADEMIC_AI_CLIENT_SECRET,
                   "Content-Type": "application/json"}
        for attempt in range(self.retries):
            r = requests.post(f"{config.ACADEMIC_AI_BASE_URL}/api/v1/llm/chat", headers=headers, json=payload,
                              timeout=self.timeout)
            if r.ok:
                content = (r.json().get("data") or {}).get("content")
                if content:
                    return AIMessage(content=content)
                err = "empty response"
            else:
                err = f"{r.status_code}: {r.text[:300]}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    break
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"AcademicAI {err}")
