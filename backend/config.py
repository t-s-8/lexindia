"""
backend/config.py

Configuration settings for LexIndia loaded from environment variables (.env).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

# Load environment variables from .env
load_dotenv(dotenv_path=ENV_PATH)

# Groq API Key (mandatory)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY or not GROQ_API_KEY.strip():
    raise ValueError(
        "GROQ_API_KEY is missing. Please set GROQ_API_KEY in your .env file."
    )

# Model & retrieval parameters
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TOP_K = int(os.getenv("TOP_K", "6"))
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "1.0"))
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "500"))
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")

# Persistent ChromaDB location
CHROMA_DB_DIR = BASE_DIR / "backend" / "chroma_db"
COLLECTION_NAME = "lex_india"
