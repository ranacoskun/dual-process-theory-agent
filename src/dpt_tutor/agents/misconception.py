"""Misconception Agent (MA), ported from misconception_classifier.ipynb.

Multi-label classification of a TQ1 answer into C1-C6 / OTHER / NO EXPLANATION / CORRECT EXPLANATION,
each with an evidence quote and a justification.

Changes from the notebook (see DECISIONS.md):
- AcademicAI has no structured-output mode, so the JSON format is written into the prompt and parsed
  (same approach as the DA and FC).
- The DA result can be passed in as extra context (D1). Without it, the input is the same as in the notebook.
"""
import re
from enum import Enum
from typing import List, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError, field_validator

from dpt_tutor import config
from dpt_tutor.llm import AcademicAIChat
from dpt_tutor.utils import parse_json, text_of

llm = AcademicAIChat(model=config.MA_MODEL)

# Question text, spectrum description, category table and instructions (unchanged from the notebook)
TQ1_PROMPT = (config.CONTENT_DIR / "misconceptions" / "TQ1.md").read_text(encoding="utf-8")


class CategoryLabel(str, Enum):
    C1 = "C1 Associating each line in spectrum with a single energy level in the source"
    C2 = "C2 Equating the energies of spectral lines and those of the energy levels in the source"
    C3 = "C3 Focusing on the number of distinct colors in a line spectrum, not the total number of lines"
    C4 = "C4 Treating atomic transitions as always involving the ground energy level"
    C5 = "C5 Using incorrect models for emission of photons"
    C6 = "C6 Confusing related concepts"
    OTHER = "OTHER"
    NO_EXPLANATION = "NO EXPLANATION"
    CORRECT_EXPLANATION = "CORRECT EXPLANATION"


def to_label(value: str) -> CategoryLabel:
    """Accepts the full label or just its code ('C1', 'OTHER', ...)."""
    v = str(value).strip().upper()
    m = re.match(r"C\d\b", v)
    for label in CategoryLabel:
        if (m and label.value.startswith(m.group(0) + " ")) or v == label.value.upper():
            return label
    raise ValueError(f"unknown category: {value}")


class CategoryAssignment(BaseModel):
    category: CategoryLabel
    evidence: str = Field(
        description="Short quote (verbatim or near-verbatim) from the student's own reasoning that supports this category. Use '[No reasoning provided]' for NO EXPLANATION when there is no text."
    )
    justification: str = Field(
        description="One short sentence explaining why this evidence fits this category."
    )

    @field_validator("category", mode="before")
    @classmethod
    def _accept_codes(cls, v):
        return to_label(v)


class ClassificationResult(BaseModel):
    assignments: List[CategoryAssignment] = Field(
        description=(
            "One or more category assignments for this student's answer. "
            "Use NO EXPLANATION alone when no real reasoning was given. "
            "Use CORRECT EXPLANATION alone when the reasoning is fully correct. "
            "Multiple categories may be listed together when the reasoning shows more than one difficulty."
        )
    )


OUTPUT_FORMAT = "OUTPUT FORMAT\nReturn ONLY a JSON object, no Markdown fences, no text outside it:\n" + """\
{
  "assignments": [
    {"category": "<one of the labels below>", "evidence": "short quote from the student", "justification": "one short sentence"}
  ]
}
Allowed category labels (copy exactly):
""" + "\n".join(f"- {label.value}" for label in CategoryLabel)

SYSTEM_PROMPT = f"{TQ1_PROMPT}\n\n{OUTPUT_FORMAT}\n"


def build_user_message(selected_answer: str, reasoning: Optional[str], da_result: Optional[dict] = None) -> str:
    reasoning_text = reasoning.strip() if reasoning and reasoning.strip() else "[No reasoning provided]"
    msg = f"Selected answer: {selected_answer}\nReasoning: {reasoning_text}"
    if da_result:
        msg += "\n\n" + format_da_context(da_result)
    return msg


def format_da_context(da: dict) -> str:
    """DA result as context for the MA (D1). The categories must still be based on the student's own words."""
    lines = ["Diagnostic agent result (context only; classify the student's own reasoning above):",
             f"- Verdict: {da['final_verdict']}"]
    for e in da["elements"]:
        status = f'present, quote: "{e["evidence"]}"' if e["present"] else "missing"
        lines.append(f"- {e['element_id']} ({e['text']}): {status}")
    return "\n".join(lines)


def da_context_from_state(da_state: dict) -> dict:
    """Builds the da_result dict from the DA's final state."""
    from dpt_tutor.agents.diagnostic import QUESTION_BANK
    texts = QUESTION_BANK[da_state["question_id"]]["elements"]
    return {
        "final_verdict": da_state["final_verdict"],
        "elements": [{"element_id": e.element_id, "text": texts.get(e.element_id, ""),
                      "present": e.present, "evidence": e.evidence}
                     for e in da_state["llm_result"].elements],
    }


class GraphState(TypedDict):
    student_id: int
    selected_answer: str
    reasoning: Optional[str]
    da_result: Optional[dict]
    result: Optional[ClassificationResult]


def classify_node(state: GraphState) -> GraphState:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=build_user_message(state["selected_answer"], state["reasoning"], state.get("da_result"))),
    ]
    resp = llm.invoke(messages)
    try:
        result = ClassificationResult.model_validate_json(parse_json(text_of(resp)))
    except (ValidationError, ValueError):
        messages += [resp, HumanMessage(content="Return ONLY the JSON object described in OUTPUT FORMAT.")]
        result = ClassificationResult.model_validate_json(parse_json(text_of(llm.invoke(messages))))
    return {**state, "result": result}


graph = StateGraph(GraphState)
graph.add_node("classify", classify_node)
graph.add_edge(START, "classify")
graph.add_edge("classify", END)
app = graph.compile()


def classify(student_id, selected_answer: str, reasoning: Optional[str],
             da_result: Optional[dict] = None) -> ClassificationResult:
    out = app.invoke({"student_id": student_id, "selected_answer": selected_answer,
                      "reasoning": reasoning, "da_result": da_result, "result": None})
    return out["result"]


def to_rows(student_id, selected_answer: str, result: ClassificationResult) -> List[dict]:
    """One row per category assignment (same columns as the notebook / reference xlsx)."""
    return [
        {"student_id": student_id, "selected_answer": selected_answer,
         "category": a.category.value, "evidence": a.evidence, "justification": a.justification}
        for a in result.assignments
    ]
