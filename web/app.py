"""THINK² web app: student pages (consent -> login -> SQ -> TQ1 + tutor -> resubmit -> finish) and an educator page.

    python web/app.py                    # http://127.0.0.1:8000  (educator page: /educator)
    python web/app.py --host 0.0.0.0     # reachable from other machines on the network

Needs WEB_SECRET_KEY and EDUCATOR_PASSWORD in .env. All data goes to outputs/student_state.db.
"""
import argparse
import io
import secrets

import pandas as pd
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.middleware.sessions import SessionMiddleware

from dpt_tutor import config
from dpt_tutor.orchestrator import Orchestrator
from dpt_tutor.report import class_summary, session_row

WEB_DIR = config.ROOT / "web"
TQ1_OPTIONS = ["5", "6", "8", "10", "11", "Other"]

app = FastAPI(title="THINK2")
app.add_middleware(SessionMiddleware, secret_key=config.WEB_SECRET_KEY or secrets.token_hex(32),
                   same_site="lax", max_age=60 * 60 * 12)
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
templates = Jinja2Templates(directory=WEB_DIR / "templates")
orch = Orchestrator()


def page(request: Request, name: str, **ctx) -> HTMLResponse:
    return templates.TemplateResponse(request, name, ctx)


def current_state(request: Request):
    sid = request.session.get("sid")
    return orch.store.load_session(sid) if sid else None


def go(url: str) -> RedirectResponse:
    return RedirectResponse(url, status_code=303)


# ------------------------------------------------------------------ student pages

@app.get("/", response_class=HTMLResponse)
def consent(request: Request):
    return page(request, "consent.html")


@app.post("/consent")
def consent_post(request: Request, choice: str = Form(...)):
    if choice != "agree":
        request.session.clear()
        return go("/thanks?declined=1")
    request.session["consent"] = True
    return go("/login")


@app.get("/login", response_class=HTMLResponse)
def login(request: Request):
    if not request.session.get("consent"):
        return go("/")
    return page(request, "login.html")


@app.post("/login")
def login_post(request: Request, code: str = Form(...)):
    if not request.session.get("consent"):
        return go("/")
    code = code.strip()
    if not code:
        return page(request, "login.html", error="Please enter your code.")
    state = orch.resume(code)
    if state is None:      # first visit: new session, consent recorded in the log
        state = orch.start(code)
        orch.store.log(state["session_id"], "ORCH", "consent_given", {})
    request.session["sid"] = state["session_id"]
    return go("/q")


@app.get("/q", response_class=HTMLResponse)
def question(request: Request):
    state = current_state(request)
    if state is None:
        return go("/")
    if state["step"] == "SQ":
        return page(request, "sq.html", state=state, result=None)
    if state["step"] in ("TQ1", "TUTOR"):
        return page(request, "tq1.html", state=state, options=TQ1_OPTIONS)
    return page(request, "done.html", state=state)


@app.post("/sq", response_class=HTMLResponse)
def sq_post(request: Request, answer: str = Form("")):
    state = current_state(request)
    if state is None or state["step"] != "SQ":
        return go("/q")
    state = orch.submit_sq(state, answer.strip())
    return page(request, "sq.html", state=state, result=state["sq"])


@app.post("/tq1")
def tq1_post(request: Request, option: str = Form(""), reasoning: str = Form("")):
    state = current_state(request)
    if state is None or state["step"] != "TQ1":
        return go("/q")
    if not option:
        return page(request, "tq1.html", state=state, options=TQ1_OPTIONS, error="Please choose an answer.")
    orch.submit_tq1(state, option, reasoning.strip())
    return go("/q")


@app.post("/tq1/resubmit")
def tq1_resubmit(request: Request, option: str = Form(""), reasoning: str = Form("")):
    state = current_state(request)
    if state is None or state["step"] != "TUTOR":
        return go("/q")
    orch.resubmit_tq1(state, option or state["tq1"]["selected_answer"], reasoning.strip())
    return go("/q")


@app.post("/api/chat")
async def chat(request: Request):
    state = current_state(request)
    text = str((await request.json()).get("text", "")).strip()
    if state is None or state["step"] != "TUTOR":
        return JSONResponse({"error": "No tutor session."}, status_code=400)
    if text and state["fc"]["status"] == "in progress":
        try:
            state = await run_in_threadpool(orch.send, state, text)
        except Exception as e:
            return JSONResponse({"error": f"The tutor didn't answer ({e}). Please send your message again."},
                                status_code=502)
    return {"dialogue": state["fc"]["dialogue"], "status": state["fc"]["status"]}


@app.get("/thanks", response_class=HTMLResponse)
def thanks(request: Request, declined: int = 0):
    return page(request, "thanks.html", declined=bool(declined))


@app.get("/logout")
def logout(request: Request):
    request.session.clear()
    return go("/")


# ------------------------------------------------------------------ educator pages

def is_educator(request: Request) -> bool:
    return bool(config.EDUCATOR_PASSWORD) and request.session.get("educator") is True


def rows():
    return [session_row(s, u) for s, u in orch.store.sessions_with_time()]


@app.get("/educator", response_class=HTMLResponse)
def educator(request: Request):
    if not is_educator(request):
        return page(request, "educator_login.html", disabled=not config.EDUCATOR_PASSWORD)
    r = rows()
    return page(request, "educator.html", rows=list(reversed(r)), summary=class_summary(r))


@app.post("/educator/login", response_class=HTMLResponse)
def educator_login(request: Request, password: str = Form("")):
    if config.EDUCATOR_PASSWORD and secrets.compare_digest(password, config.EDUCATOR_PASSWORD):
        request.session["educator"] = True
        return go("/educator")
    return page(request, "educator_login.html", disabled=not config.EDUCATOR_PASSWORD, error="Wrong password.")


@app.get("/educator/s/{session_id}", response_class=HTMLResponse)
def educator_session(request: Request, session_id: str):
    if not is_educator(request):
        return go("/educator")
    state = orch.store.load_session(session_id)
    if state is None:
        return go("/educator")
    events = orch.store.events(session_id).to_dict("records")
    return page(request, "educator_session.html", s=state, events=events)


@app.get("/educator/export.csv")
def educator_export(request: Request):
    if not is_educator(request):
        return go("/educator")
    buf = io.StringIO()
    pd.DataFrame(rows()).to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=think2_sessions.csv"})


@app.get("/educator/logout")
def educator_logout(request: Request):
    request.session.pop("educator", None)
    return go("/educator")


if __name__ == "__main__":
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    if not config.WEB_SECRET_KEY:
        print("Note: WEB_SECRET_KEY is empty, so logins reset when the app restarts. Set it in .env.")
    uvicorn.run(app, host=args.host, port=args.port)
