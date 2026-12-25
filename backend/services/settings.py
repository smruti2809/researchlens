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

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent

# Load .env from fixed places, whatever folder the server is started from:
# the project root first, then backend/. Real environment variables win.
for _env_file in (PROJECT_DIR / ".env", BACKEND_DIR / ".env"):
    if _env_file.is_file():
        load_dotenv(_env_file, override=False)

# Keep the downloaded embedding model inside the project folder, not the
# user's home cache (which can be locked by antivirus/OneDrive on Windows).
# Set before sentence-transformers / huggingface_hub are imported anywhere.
os.environ.setdefault("HF_HOME", str(PROJECT_DIR / ".hf_cache"))


def model_cache_dir() -> Path:
    """Folder the embedding model is downloaded into."""
    return Path(os.environ["HF_HOME"]) / "sentence-transformers"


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
    return _int("MAX_UPLOAD_MB", 50) * 1024 * 1024


def max_pdf_pages() -> int:
    return _int("MAX_PDF_PAGES", 200)


def extraction_timeout_seconds() -> float:
    return _float("EXTRACTION_TIMEOUT_S", 60.0)


# --- Authentication --------------------------------------------------------

def jwt_secret() -> str | None:
    """JWT_SECRET from the environment / .env, if set."""
    return (os.getenv("JWT_SECRET") or "").strip() or None


def jwt_secret_file() -> Path:
    """Where an auto-generated secret is kept when JWT_SECRET is not set."""
    return storage_dir() / ".jwt_secret"


def jwt_expire_minutes() -> int:
    return _int("JWT_EXPIRE_MINUTES", 60)


# --- Rate limits: "requests/seconds" per user -----------------------------

DEFAULT_RATE_LIMITS = {
    "login": "10/300",
    "upload": "60/60",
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


# Chosen on the practice question set (evaluation/qa_dev.json, --sweep):
# at 0.54 all 12 out-of-corpus questions were refused and 15% of answerable
# ones, with answer accuracy 42% vs 46% without a cut-off.
DEFAULT_MAX_ANSWER_DISTANCE = 0.54


def max_answer_distance() -> float | None:
    """RELEVANCE_MAX_DISTANCE: if even the best retrieved passage is further
    than this (cosine distance), /query answers that the papers do not cover
    the question. Default 0.54; set it to "off" to never refuse on distance."""
    raw = (os.getenv("RELEVANCE_MAX_DISTANCE") or "").strip().lower()
    if raw in {"off", "none", "0"}:
        return None
    try:
        return float(raw) if raw else DEFAULT_MAX_ANSWER_DISTANCE
    except ValueError:
        return DEFAULT_MAX_ANSWER_DISTANCE
