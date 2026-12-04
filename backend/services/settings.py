"""
ResearchLens - runtime settings.

Every value is read from the environment at call time (not import time),
so tests and deployments can change them without touching code.
Secrets such as JWT_SECRET and LLM_API_KEY live only in .env, never in git.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def storage_dir() -> Path:
    """Folder for the JSON paper store, user store and audit log."""
    path = Path(os.getenv("RESEARCHLENS_STORAGE_DIR", BACKEND_DIR / "storage"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def chroma_dir() -> Path:
    """Folder for the ChromaDB vector store (gitignored)."""
    return Path(os.getenv("CHROMA_PERSIST_DIR", BACKEND_DIR / "chroma_data"))


# --- Upload limits -------------------------------------------------------

def max_upload_bytes() -> int:
    return _int("MAX_UPLOAD_MB", 20) * 1024 * 1024


def max_pdf_pages() -> int:
    return _int("MAX_PDF_PAGES", 100)


def extraction_timeout_seconds() -> float:
    return _float("EXTRACTION_TIMEOUT_S", 60.0)


# --- Authentication --------------------------------------------------------

def jwt_secret() -> str | None:
    return os.getenv("JWT_SECRET") or None


def jwt_expire_minutes() -> int:
    return _int("JWT_EXPIRE_MINUTES", 60)


# --- Rate limits: "requests/seconds" per user -----------------------------

DEFAULT_RATE_LIMITS = {
    "login": "10/300",
    "upload": "10/60",
    "query": "20/60",
    "search": "30/60",
    "analysis": "30/60",
}


def rate_limit(bucket: str) -> tuple[int, int]:
    raw = os.getenv(f"RATE_LIMIT_{bucket.upper()}", DEFAULT_RATE_LIMITS.get(bucket, "30/60"))
    try:
        count, seconds = raw.split("/")
        return int(count), int(seconds)
    except ValueError:
        return 30, 60


# --- LLM (optional) --------------------------------------------------------

def llm_api_key() -> str | None:
    return os.getenv("LLM_API_KEY") or None


def llm_model() -> str:
    return os.getenv("LLM_MODEL", "claude-sonnet-4-6")
