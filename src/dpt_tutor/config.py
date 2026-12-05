"""Paths and settings. Secrets come from .env (see .env.example), never from code."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

CONTENT_DIR = ROOT / "content"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

# Student answer files
SQ_ANSWERS_FILE = DATA_DIR / "FictiveStudentAnswers_SQ.txt"
TQ1_ANSWERS_FILE = DATA_DIR / "student_answers.md"
MA_REFERENCE_FILE = DATA_DIR / "students_answers_classification_gpt5_v3.xlsx"   # earlier GPT-5 MA run

ACADEMIC_AI_BASE_URL = os.getenv("ACADEMIC_AI_BASE_URL", "https://it-u-api.academic-ai.at")
ACADEMIC_AI_CLIENT_ID = os.getenv("ACADEMIC_AI_CLIENT_ID", "")
ACADEMIC_AI_CLIENT_SECRET = os.getenv("ACADEMIC_AI_CLIENT_SECRET", "")
ACADEMIC_AI_MODEL = os.getenv("ACADEMIC_AI_MODEL", "gpt-5-mini")

DA_MODEL = os.getenv("DA_MODEL") or ACADEMIC_AI_MODEL
MA_MODEL = os.getenv("MA_MODEL") or ACADEMIC_AI_MODEL
FC_MODEL = os.getenv("FC_MODEL") or ACADEMIC_AI_MODEL

FC_MAX_TURNS = int(os.getenv("FC_MAX_TURNS", "30"))
INSTRUCTIONAL_LANGUAGE = "English"

# Web app (web/app.py)
WEB_SECRET_KEY = os.getenv("WEB_SECRET_KEY", "")          # signs the login cookie; set a long random string
EDUCATOR_PASSWORD = os.getenv("EDUCATOR_PASSWORD", "")    # educator page is disabled while this is empty
