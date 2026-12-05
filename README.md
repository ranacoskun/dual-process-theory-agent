# DPT multi-agent feedback system (Study 3)

A misconception-informed multi-agent feedback system for physics problem solving. The three agents were first built and tested as separate Jupyter notebooks. This project
ports them, with their logic unchanged, into one Python package.

Status: the three agents are ported; the orchestrator runs SQ → DA → TQ1 → DA → MA → FC → TQ1 resubmit
and writes every step to a shared student log; the THINK² web app has a student page and an
educator page.

## Layout

```
content/                 educator-owned text: edit these, not the code
  questions/SQ.md, TQ1.md          DA prompts (rubric, equivalent wordings, rules)
  misconceptions/TQ1.md            MA prompt: question, spectrum, categories C1–C6, instructions
  feedback/FC_*.md                 FC system prompt + knowledge base (unchanged)
data/                    student answers + the earlier GPT-5 MA run (reference)
src/dpt_tutor/
  config.py              paths and settings (.env)
  llm.py                 AcademicAI client used by all agents
  data.py, utils.py      answer-file loaders, JSON parsing
  agents/diagnostic.py   DA: CORRECT / NEEDS SUPPORT + rubric element checks + deterministic rules
  agents/misconception.py MA: C1–C6 / OTHER / NO EXPLANATION / CORRECT EXPLANATION, optional DA context
  agents/feedback.py     FC: Tasks B → C → D tutor, calculator, leak guard, simulated students
  orchestrator.py        routing between the agents (meta-agent), writes to the store
  store.py               Layer 2: student state + event log in outputs/student_state.db
  report.py              per-student rows and class counts for the educator page / CSV
scripts/                 batch runs (replace the notebooks' "full run" cells)
web/                     THINK² web app (FastAPI): student pages + educator page
  app.py                 routes; templates/ (HTML pages); static/ (CSS, chat script, logo, KaTeX + marked)
tests/                   pytest, no API calls (the LLM is faked)
outputs/                 everything the scripts write (not in git)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
cp .env.example .env                 # then fill in the AcademicAI client id and secret
```
The default model is `gpt-5-mini`. To use another model, change `ACADEMIC_AI_MODEL` in `.env`;
`DA_MODEL`, `MA_MODEL`, and `FC_MODEL` can override it for individual agents.

## Run

```bash
pytest                                              # unit tests, no API calls

python scripts/run_diagnostic.py --limit 5          # small DA test run on SQ and TQ1
python scripts/run_diagnostic.py                    # full DA run -> outputs/diagnostic_SQ.csv, diagnostic_TQ1.csv

python scripts/run_misconception.py --limit 10      # MA as in the notebook (raw answers)
python scripts/run_misconception.py --with-da       # MA on DA = NEEDS SUPPORT only, with DA context (D1)
python scripts/compare_ma.py outputs/misconception_TQ1_with_da.csv   # agreement with the GPT-5 reference run

python scripts/simulate_students.py --per-category 1   # FC with simulated students -> fc_turns.csv, fc_transcripts.json

python scripts/simulate_full.py --n 4               # simulated students through the whole flow (orchestrator)
python scripts/export_log.py                        # student log -> log_sessions.csv, log_events.csv, log_transcripts.json
```

## Web app

```bash
python web/app.py --port 8080                  # http://127.0.0.1:8080  -> consent, login with a participant code, SQ, TQ1 + tutor
                                                # http://127.0.0.1:8080/educator  -> class overview, per-student detail, CSV
python web/app.py --host 0.0.0.0 --port 8080   # reachable from other computers in the same network
```
