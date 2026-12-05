"""Feedback Agent (FC)

Guides a student through Tasks B -> C -> D of the spectroscopy tutorial, following FC_system_prompt.md and
FC_knowledge_base.md (unchanged). Code adds: MA label -> FC category mapping, tracked state, calculator
(Python evaluates the student's expressions), leak guard, max-turns stop rule, simulated students.

"""
import ast
import json
import operator
import re
from typing import List, Literal, Optional, TypedDict

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError

from dpt_tutor import config
from dpt_tutor.llm import AcademicAIChat
from dpt_tutor.utils import parse_json, text_of as _text

llm = AcademicAIChat(model=config.FC_MODEL)

FC_DIR = config.CONTENT_DIR / "feedback"
FC_PROMPT = (FC_DIR / "FC_system_prompt.md").read_text(encoding="utf-8")
FC_KB = (FC_DIR / "FC_knowledge_base.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- MA label -> FC category
FC_CATEGORY = {
    "C1": "M1",
    "C2": "M2",
    "C3": "OTHERS",
    "C4": "OTHERS",
    "C5": "OTHERS",
    "C6": "OTHERS",
    "OTHER": "OTHERS",
    "NO EXPLANATION": "NO EXPLANATION",
    "CORRECT EXPLANATION": None,   # skips the FC
}
PRIORITY = ["M1", "M2", "OTHERS", "NO EXPLANATION"]


def ma_code(label) -> str:
    """'C1 Associating ...' or 'C1' -> 'C1'; works for both MA output formats."""
    label = str(label).strip().upper()
    m = re.match(r"C\d", label)
    if m:
        return m.group(0)
    for name in ("CORRECT EXPLANATION", "NO EXPLANATION", "OTHER"):
        if label.startswith(name):
            return name
    return "OTHER"


def fc_category(ma_labels: list) -> Optional[str]:
    codes = [ma_code(l) for l in ma_labels]
    if codes and all(c == "CORRECT EXPLANATION" for c in codes):
        return None
    cats = {FC_CATEGORY[c] for c in codes if FC_CATEGORY.get(c)}
    for p in PRIORITY:
        if p in cats:
            return p
    return "NO EXPLANATION"


# ---------------------------------------------------------------- static context (Task C diagram)
TASK_C_DIAGRAM = """\
Energy levels for an electron in a hydrogen atom (spacing not to scale)

  E6 = -0.38 eV  ──────────
  E5 = -0.54 eV  ──────────
  E4 = -0.85 eV  ──────────
  E3 = -1.5 eV   ──────────

  E2 = -3.4 eV   ──────────



  E1 = -13.6 eV  ──────────  (ground level)"""


# ---------------------------------------------------------------- calculator
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 400:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers, + - * / ** and brackets are allowed")


def safe_eval(expr: str) -> float:
    expr = expr.replace("^", "**").replace("×", "*").replace("·", "*").replace("−", "-")
    return float(_eval(ast.parse(expr, mode="eval")))


# ---------------------------------------------------------------- leak guard
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")

def _lv(n):  # "E6", "E_6", "E_{6}", "E₆"
    return rf"E\s*_?\{{?[{n}{chr(0x2080 + n)}]\}}?"

LEAK_RULES = [  # (name, tasks where it applies, regex)
    ("formula E = hf",        {"B"}, r"\bE\s*=\s*h\s*\*?\s*(f|ν|nu)\b"),
    ("formula E = hc/λ",      {"B"}, r"h\s*\*?\s*c\s*/\s*(λ|\\?lambda)"),
    ("relation f = c/λ",      {"B"}, r"\bf\s*=\s*c\s*/|\bc\s*=\s*(λ|\\?lambda)\s*\*?\s*f\b"),
    ("energy of line 2",      {"B"}, r"3\.0[23]\s*eV"),
    ("energy of line 3",      {"B"}, r"2\.8[67]\s*eV"),
    ("energy of line 4",      {"B"}, r"2\.5[45]\s*eV"),
    ("energy of line 5",      {"B"}, r"1\.89\s*eV"),
    ("formula Ei - Ef",       {"C"}, r"E\s*_?\{?(i|initial|upper|higher|n)\}?\s*[-−–]\s*E\s*_?\{?(f|final|lower|m)\b"),
    ("transition E6 - E2",    {"C"}, _lv(6) + r"\s*[-−–]\s*" + _lv(2)),
    ("transition E5 - E2",    {"C"}, _lv(5) + r"\s*[-−–]\s*" + _lv(2)),
    ("transition E4 - E2",    {"C"}, _lv(4) + r"\s*[-−–]\s*" + _lv(2)),
    ("transition E3 - E2",    {"C"}, _lv(3) + r"\s*[-−–]\s*" + _lv(2)),
]


def _norm(s: str) -> str:
    s = (s or "").translate(_SUB).lower().replace("λ", "lambda").replace("ν", "nu")
    s = re.sub(r"[−–—]", "-", s)
    return re.sub(r"[\s_{}*\\$]", "", s)


def find_leaks(message, current_task, student_text, calc_results, hint_level, revealed) -> list:
    if hint_level >= 4 or revealed:
        return []
    said = _norm(student_text)
    leaks = []
    for name, tasks, pattern in LEAK_RULES:
        if current_task not in tasks:
            continue
        for m in re.finditer(pattern, message, flags=re.I):
            frag = m.group(0)
            if _norm(frag) in said:
                continue
            nums = [float(x) for x in re.findall(r"\d+\.\d+", frag)]
            if nums and any(abs(n - r) < 0.015 for n in nums for r in calc_results):
                continue
            leaks.append(name)
            break
    return leaks


# ---------------------------------------------------------------- turn output schema
class TutorTurn(BaseModel):
    message: str = Field(description="The only part the student sees.")
    task: Literal["B", "C", "D"] = Field(description="Task the student is working on after this message.")
    subgoal: str
    hint_level: int = Field(ge=0, le=4)
    concepts_established: List[str] = []
    misconceptions_demonstrated: List[str] = []
    outstanding_difficulties: List[str] = []
    hint_given: str = ""
    answer_revealed_on_request: bool = False
    session_complete: bool = False


# ---------------------------------------------------------------- prompt
OUTPUT_FORMAT = """\
OUTPUT FORMAT
Return ONLY a JSON object, no Markdown fences, no text outside it:
{
  "message": "what the student sees",
  "task": "B" | "C" | "D",
  "subgoal": "short description of the current subgoal",
  "hint_level": 0-4,
  "concepts_established": ["new concepts the student demonstrated correctly"],
  "misconceptions_demonstrated": ["difficulties the student actually showed in this turn"],
  "outstanding_difficulties": ["unresolved issues right now"],
  "hint_given": "short description of the hint in this message, or empty",
  "answer_revealed_on_request": true | false,
  "session_complete": true | false
}
- "message" is the only part the student sees. Never mention categories, hint levels, tracking or this JSON in it.
- "task": the task the student works on AFTER this message. If you close Task B and present Task C in this message, use "C". Never skip a task.
- "hint_level": 0 = open task or question, 1 = reconsider an aspect, 2 = point to a relationship, principle, analogy or unit check,
  3 = explicit hint, 4 = formula or missing information given.
- "answer_revealed_on_request": true only if the student explicitly asked for the answer and you gave it.
- "session_complete": true only when all Task D completion criteria are met.
- Numerical expressions in the student's message are evaluated by Python and given to you as CALCULATOR RESULTS. Use those numbers and never do arithmetic yourself. If the student reports a result without an expression, ask them to write the expression they used.
"""


def build_system_prompt(state) -> str:
    tracked = {k: v for k, v in state["tracked"].items() if k != "calc_results"}
    reasoning = state["tq1_reasoning"] or "[No reasoning provided]"
    return f"""{FC_PROMPT}

SUPPLEMENTARY KNOWLEDGE BASE
{FC_KB}

SESSION CONTEXT (internal - never reveal to the student)
- Instructional language: {config.INSTRUCTIONAL_LANGUAGE}
- The tutorial file is not attached. Everything you need (task texts, data, constants, diagram) is in this prompt.
- Misconception Component classification: {state["fc_category"]}
- The student's earlier answer to the target question (minimum number of energy levels for a spectrum with 11 lines):
  selected {state["tq1_answer"]}; reasoning: "{reasoning}"
- Task C energy-level diagram (show it as a code block when presenting Task C):
{TASK_C_DIAGRAM}

TRACKED STATE (your own notes from previous turns)
{json.dumps(tracked, ensure_ascii=False, indent=2)}

{OUTPUT_FORMAT}"""


def build_messages(state) -> list:
    msgs = [SystemMessage(content=build_system_prompt(state)), *state["history"]]
    msgs.append(HumanMessage(content=state["student_input"] or "[Session start - give your first response.]"))
    if state["guard_violations"]:
        msgs.append(SystemMessage(content=(
            "REVISION NEEDED: your draft message revealed " + ", ".join(state["guard_violations"]) +
            " before the student produced it. Rewrite the message without revealing it; give a smaller hint instead."
        )))
    return msgs


# ---------------------------------------------------------------- graph
class FAState(TypedDict):
    student_id: str
    fc_category: str
    tq1_answer: str
    tq1_reasoning: str
    history: list               # HumanMessage = student, AIMessage = tutor message text
    tracked: dict
    student_input: Optional[str]
    draft: Optional[dict]
    calc_results: list          # results of this turn's calculator calls
    guard_violations: list
    regenerations: int
    log: list
    done: bool
    status: str                 # "in progress" | "completed" | "unresolved"


def initial_tracked() -> dict:
    return {"task": "B", "subgoal": "", "hint_level": 0, "turns": 0,
            "concepts_established": [], "misconceptions_demonstrated": [],
            "outstanding_difficulties": [], "hints_given": [], "calc_results": []}


def guard_node(state: FAState):
    d = state["draft"]
    student_text = " ".join(_text(m) for m in state["history"] if isinstance(m, HumanMessage))
    student_text += " " + (state["student_input"] or "")
    leaks = find_leaks(d["message"], state["tracked"]["task"], student_text,
                       state["tracked"]["calc_results"] + state["calc_results"],
                       d["hint_level"], d["answer_revealed_on_request"])
    return {"guard_violations": leaks, "regenerations": state["regenerations"] + (1 if leaks else 0)}


def after_guard(state: FAState) -> str:
    return "tutor" if state["guard_violations"] and state["regenerations"] <= 1 else "update"


def update_node(state: FAState):
    d, t = state["draft"], dict(state["tracked"])
    flags = [f"leak not fixed: {v}" for v in state["guard_violations"]]

    order = "BCD"
    new_task = d["task"]
    if order.index(new_task) - order.index(t["task"]) not in (0, 1):
        flags.append(f"task jump {t['task']}->{new_task} ignored")
        new_task = t["task"]

    t.update(task=new_task, subgoal=d["subgoal"], hint_level=d["hint_level"],
             outstanding_difficulties=d["outstanding_difficulties"])
    for k in ("concepts_established", "misconceptions_demonstrated"):
        t[k] = t[k] + [x for x in d[k] if x not in t[k]]
    if d["hint_given"]:
        t["hints_given"] = t["hints_given"] + [d["hint_given"]]
    t["calc_results"] = t["calc_results"] + state["calc_results"]
    t["turns"] += 1

    completed = d["session_complete"] and new_task == "D"
    status = "completed" if completed else ("unresolved" if t["turns"] >= config.FC_MAX_TURNS else "in progress")

    history = list(state["history"])
    if state["student_input"]:
        history.append(HumanMessage(content=state["student_input"]))
    history.append(AIMessage(content=d["message"]))

    row = {
        "student_id": state["student_id"], "fc_category": state["fc_category"], "turn": t["turns"],
        "student_input": state["student_input"], "tutor_message": d["message"],
        "task": new_task, "subgoal": d["subgoal"], "hint_level": d["hint_level"],
        "hint_given": d["hint_given"],
        "misconceptions_demonstrated": "; ".join(d["misconceptions_demonstrated"]),
        "concepts_established": "; ".join(d["concepts_established"]),
        "outstanding_difficulties": "; ".join(d["outstanding_difficulties"]),
        "answer_revealed_on_request": d["answer_revealed_on_request"],
        "calc_results": "; ".join(f"{r:.4g}" for r in state["calc_results"]),
        "regenerations": state["regenerations"], "flags": "; ".join(flags) or None,
        "status": status,
    }
    return {"tracked": t, "history": history, "log": state["log"] + [row],
            "done": status != "in progress", "status": status}


def calc_from_text(text: str, limit: int = 5) -> list:
    """Finds numerical expressions in the student's message and evaluates them exactly as written."""
    t = (text or "").replace("×", "*").replace("·", "*").replace("−", "-").replace("^", "**")
    t = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", t)          # 6.62x10**-34
    found = []
    for c in re.findall(r"[\d.(][\d.\s+\-*/()eE]*[\d)]", t):
        c = c.strip()
        bare = re.sub(r"[eE][+\-]?\d+", "", c)              # ignore exponents like e-19
        if not re.search(r"[+\-*/]", bare) or len(re.findall(r"\d+(?:\.\d+)?", bare)) < 2:
            continue
        try:
            found.append((c, safe_eval(c)))
        except Exception:
            pass
    return list(dict.fromkeys(found))[:limit]


def tutor_node(state: FAState):
    msgs = build_messages(state)
    results = calc_from_text(state["student_input"])
    calc = list(state["calc_results"]) + [v for _, v in results if v not in state["calc_results"]]
    if results:
        msgs.append(HumanMessage(content="CALCULATOR RESULTS (Python, the student's expressions exactly as written):\n"
                                 + "\n".join(f"{e} = {v:.6g}" for e, v in results)))
    resp = llm.invoke(msgs)
    try:
        turn = TutorTurn.model_validate_json(parse_json(_text(resp)))
    except (ValidationError, ValueError):
        msgs += [resp, HumanMessage(content="Return ONLY the JSON object described in OUTPUT FORMAT.")]
        turn = TutorTurn.model_validate_json(parse_json(_text(llm.invoke(msgs))))
    return {"draft": turn.model_dump(), "calc_results": calc}


graph = StateGraph(FAState)
graph.add_node("tutor", tutor_node)
graph.add_node("guard", guard_node)
graph.add_node("update", update_node)
graph.add_edge(START, "tutor")
graph.add_edge("tutor", "guard")
graph.add_conditional_edges("guard", after_guard, {"tutor": "tutor", "update": "update"})
graph.add_edge("update", END)
app = graph.compile()


graph = StateGraph(FAState)
graph.add_node("tutor", tutor_node)
graph.add_node("guard", guard_node)
graph.add_node("update", update_node)
graph.add_edge(START, "tutor")
graph.add_edge("tutor", "guard")
graph.add_conditional_edges("guard", after_guard, {"tutor": "tutor", "update": "update"})
graph.add_edge("update", END)
app = graph.compile()


# ---------------------------------------------------------------- session helpers
def start_session(row) -> dict:
    """Creates a session and returns it after the FC's first message (Task B)."""
    state: FAState = {
        "student_id": str(row.student_id), "fc_category": row.fc_category,
        "tq1_answer": str(row.tq1_answer), "tq1_reasoning": row.tq1_reasoning,
        "history": [], "tracked": initial_tracked(), "student_input": None,
        "draft": None, "calc_results": [], "guard_violations": [], "regenerations": 0,
        "log": [], "done": False, "status": "in progress",
    }
    return app.invoke(state)


def send(session: dict, text: str) -> dict:
    """One student message -> one tutor turn."""
    return app.invoke({**session, "student_input": text, "draft": None, "calc_results": [],
                       "guard_violations": [], "regenerations": 0})


def last_message(session: dict) -> str:
    return _text(session["history"][-1])


def show_transcript(session: dict):
    print(f"Student {session['student_id']} | {session['fc_category']} | {session['status']}\n")
    for m in session["history"]:
        who = "STUDENT" if isinstance(m, HumanMessage) else "TUTOR"
        print(f"{who}: {_text(m)}\n")


# ---------------------------------------------------------------- simulated students
SIM_PERSONAS = {
    "M1": "You believe each spectral line corresponds to one energy level of the atom.",
    "M2": "You believe the energy of a photon (a spectral line) equals the energy of one energy level.",
    "OTHERS": "Your ideas are partly right, but you have your own mistaken reasoning (see your earlier answer).",
    "NO EXPLANATION": "You are unsure and give short, vague answers at first.",
}

SIM_SYSTEM = """You are role-playing a first-year university physics student in a tutoring chat about atomic spectra.
Your earlier answer to "minimum number of energy levels for a spectrum with 11 lines": {answer}. Your reasoning was: "{reasoning}"
{persona}
Behave realistically:
- Make the mistakes that follow from your beliefs, and sometimes ordinary ones (forgetting c in E = h/lambda, forgetting nm -> m or J -> eV).
- Change your mind only when the tutor's questions make you notice a contradiction.
- Reply in 1-3 short sentences. Write numerical expressions in plain text, e.g. 6.62e-34*3e8/410.2e-9.
- Never mention that you are role-playing. Reply only with the student's message."""

sim_llm = llm


def simulate(row, max_turns: int = config.FC_MAX_TURNS) -> dict:
    sys = SystemMessage(content=SIM_SYSTEM.format(
        answer=row.tq1_answer, reasoning=row.tq1_reasoning or "[none]",
        persona=SIM_PERSONAS[row.fc_category]))
    s = start_session(row)
    while not s["done"] and s["tracked"]["turns"] < max_turns:
        # roles flipped for the simulator: tutor = Human, student = AI
        flipped = [HumanMessage(content=_text(m)) if isinstance(m, AIMessage) else AIMessage(content=_text(m))
                   for m in s["history"]]
        reply = _text(sim_llm.invoke([sys, *flipped])).strip()
        s = send(s, reply)
    return s


def run_simulations(df: pd.DataFrame, n_per_category: int = 2, seed: int = 0) -> list:
    sample = pd.concat([g.sample(min(n_per_category, len(g)), random_state=seed)
                        for _, g in df.groupby("fc_category")])
    sessions = []
    for row in sample.itertuples(index=False):
        try:
            s = simulate(row)
            sessions.append(s)
            print(f"student {row.student_id} [{row.fc_category}]: {s['status']}, {s['tracked']['turns']} turns, "
                  f"task {s['tracked']['task']}")
        except Exception as e:
            print(f"student {row.student_id} [{row.fc_category}]: ERROR {e}")
    return sessions
