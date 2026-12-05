"""Simulated students through the full flow (SQ -> TQ1 -> MA -> tutor), using the orchestrator.

    python scripts/simulate_full.py --n 4

TQ1 answers are real (data/student_answers.md). There are no real SQ answers for the same students, so each
simulated student gets a fictive SQ answer (FictiveStudentAnswers_SQ.txt) in turn: this tests the flow, not
the SQ-TQ1 relation. Everything is written to outputs/student_state.db; see scripts/export_log.py.
"""
import argparse

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from dpt_tutor import config
from dpt_tutor.agents.feedback import SIM_PERSONAS, SIM_SYSTEM, sim_llm
from dpt_tutor.data import load_sq, load_tq1
from dpt_tutor.orchestrator import Orchestrator


def simulate(orch: Orchestrator, sq_answer: str, row, max_turns: int = config.FC_MAX_TURNS) -> dict:
    state = orch.start(f"sim_{row.student_id}")
    state = orch.submit_sq(state, sq_answer)
    state = orch.submit_tq1(state, row.selected_answer, row.response)
    if state["step"] != "TUTOR":
        return state
    system = SystemMessage(content=SIM_SYSTEM.format(
        answer=row.selected_answer, reasoning=row.response or "[none]", persona=SIM_PERSONAS[state["fc_category"]]))
    while state["fc"]["status"] == "in progress" and state["fc"]["turns"] < max_turns:
        # roles flipped for the simulator: tutor = Human, student = AI
        flipped = [HumanMessage(content=m["text"]) if m["role"] == "tutor" else AIMessage(content=m["text"])
                   for m in state["fc"]["dialogue"]]
        reply = sim_llm.invoke([system, *flipped]).content.strip()
        state = orch.send(state, reply)
    # the simulated student confirms the original TQ1 answer (no revision is simulated yet)
    return orch.resubmit_tq1(state, row.selected_answer, row.response)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4, help="number of simulated students")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    orch = Orchestrator()
    sq = load_sq()["response"].tolist()
    sample = load_tq1().sample(args.n, random_state=args.seed)
    for i, row in enumerate(sample.itertuples(index=False)):
        try:
            s = simulate(orch, sq[i % len(sq)], row)
            fc = s["fc"] or {}
            print(f"student {row.student_id}: SQ {s['sq']['verdict']}, TQ1 {s['tq1']['verdict']}, "
                  f"MA {s['ma']['labels'] if s['ma'] else '-'}, FC {s['fc_category'] or '-'}, "
                  f"{s['outcome'] or s['step']}, {fc.get('turns', 0)} tutor turns")
        except Exception as e:
            print(f"student {row.student_id}: ERROR {e}")
