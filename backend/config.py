"""
backend/config.py

Single source of truth for LexIndia configuration loaded from environment (.env).
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

# Load environment variables from .env
load_dotenv(dotenv_path=ENV_PATH)

# Groq API Key (validated loudly at server startup, not import time, so ingest works offline)
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()


def get_groq_api_key() -> str:
    """Returns the active GROQ_API_KEY from the environment (or loaded .env)."""
    return (os.getenv("GROQ_API_KEY") or "").strip()


def require_groq_api_key() -> str:
    """Fails loudly if GROQ_API_KEY is missing or blank."""
    key = get_groq_api_key()
    if not key:
        msg = (
            "FATAL: GROQ_API_KEY is missing. "
            "Copy .env.example to .env and set GROQ_API_KEY to a valid Groq key "
            "(starts with gsk_, free tier at https://console.groq.com/keys)."
        )
        print(msg, file=sys.stderr)
        raise RuntimeError(msg)
    return key


# Model configuration (defined once here; imported everywhere else)
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip()
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-120b").strip()

# Retrieval & gate parameters (single source of truth)
TOP_K = int(os.getenv("TOP_K", "4"))
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "512"))
ANSWER_CACHE_MAX = int(os.getenv("ANSWER_CACHE_MAX", "50"))
PREWARM_CACHE = os.getenv("PREWARM_CACHE", "true").strip().lower() in {"1", "true", "yes"}
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "1.2"))
MAX_CHUNKS_PER_SOURCE = int(os.getenv("MAX_CHUNKS_PER_SOURCE", "2"))
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "500"))
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "").strip()

# Demo questions pre-warmed into the LRU cache at startup.
# Exact-article and refusal questions cost 0 Groq calls; only the last 2 invoke Groq.
DEMO_QUESTIONS = (
    "What is Article 32?",
    "What is Article 21?",
    "What is Article 14?",
    "What is Article 19?",
    "What is Article 368?",
    "What is Article 370?",
    "What is Article 226?",
    "Who won the 2011 Cricket World Cup?",
    "What is the basic structure doctrine?",
    "Is the right to privacy a fundamental right?",
)

# Persistent ChromaDB location
DATA_DIR = BASE_DIR / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"
CHROMA_DB_DIR = BASE_DIR / "backend" / "chroma_db"
COLLECTION_NAME = "lex_india"

# Constitution ingest validation
MIN_CONSTITUTION_ARTICLES = 448
CANARY_ARTICLES = ("14", "19", "21", "32", "226", "334", "338", "356", "368", "370")
