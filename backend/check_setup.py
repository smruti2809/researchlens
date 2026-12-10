"""
ResearchLens setup check.

Run from the backend folder, with the venv active:

    python check_setup.py

It checks everything the server needs, downloads the embedding model if it
is missing, and prints OK / FIX lines. When every line is OK, start the
server with:  uvicorn main:app --reload
"""
from __future__ import annotations

import importlib
import os
import sys
import time
import traceback

# Must come before any AI library is imported: it loads .env and points the
# model download folder (HF_HOME) at <project>/.hf_cache.
from services import settings  # noqa: E402

OK, FIX = "  [ OK ]", "  [FIX ]"
problems = 0


def report(ok: bool, message: str, fix: str = "") -> bool:
    global problems
    print(f"{OK if ok else FIX} {message}")
    if not ok:
        problems += 1
        if fix:
            for line in fix.splitlines():
                print(f"         -> {line}")
    return ok


def main() -> int:
    print("ResearchLens setup check\n")

    # 1. Python version ------------------------------------------------------
    v = sys.version_info
    report(
        (3, 10) <= (v.major, v.minor) <= (3, 12),
        f"Python {v.major}.{v.minor}.{v.micro}  ({sys.executable})",
        "Use Python 3.10, 3.11 or 3.12. On Windows:\n"
        "  rmdir /s /q venv\n  py -3.12 -m venv venv\n  venv\\Scripts\\activate\n"
        "  pip install -r requirements-dev.txt",
    )
    if sys.prefix == sys.base_prefix:
        report(False, "Virtual environment is not active",
               "Run  venv\\Scripts\\activate  (Windows) or  source venv/bin/activate")

    # 2. Packages ---------------------------------------------------------------
    missing = []
    for module in ("fastapi", "uvicorn", "fitz", "pydantic", "dotenv", "jwt",
                   "networkx", "numpy", "chromadb", "sentence_transformers", "multipart"):
        try:
            importlib.import_module(module)
        except Exception:
            missing.append(module)
    if not report(not missing, "Required packages installed" if not missing else f"Missing packages: {', '.join(missing)}",
                  "pip install -r requirements-dev.txt"):
        print("\nInstall the packages first, then run this check again.")
        return 1
    import numpy

    report(numpy.__version__.startswith("1."), f"NumPy {numpy.__version__}",
           'ChromaDB 0.5 needs NumPy 1.x:  pip install "numpy<2"')

    # 3. Settings and secrets ------------------------------------------------------
    env_file = next((p for p in (settings.PROJECT_DIR / ".env", settings.BACKEND_DIR / ".env") if p.is_file()), None)
    stray = [p for p in (settings.PROJECT_DIR / ".env.txt", settings.BACKEND_DIR / ".env.txt") if p.is_file()]
    if stray:
        report(False, f"Found {stray[0].name} - Windows added .txt to the name",
               f'Rename it:  ren "{stray[0]}" .env')
    if env_file:
        print(f"{OK} .env found: {env_file}")
    else:
        print(f"  [INFO] No .env file (optional for local use; see .env.example)")

    from services import auth

    if settings.jwt_secret():
        print(f"{OK} Login secret: JWT_SECRET from .env")
    else:
        auth._secret()
        print(f"{OK} Login secret: auto-generated and saved in {settings.jwt_secret_file()}")

    print(f"  [INFO] LLM: {'LLM_API_KEY set - LLM extraction and answers' if settings.llm_api_key() else 'no LLM_API_KEY - built-in extractor and quote-based answers'}")

    # 4. Storage is writable --------------------------------------------------------
    try:
        probe = settings.storage_dir() / ".write_test"
        probe.write_text("ok")
        probe.unlink()
        report(True, f"Storage folder writable: {settings.storage_dir()}")
    except OSError as exc:
        report(False, f"Cannot write to {settings.storage_dir()}: {exc}",
               "Move the project out of a protected/synced folder (e.g. OneDrive) or fix folder permissions.")

    # 5. Embedding model (downloads on first run) -----------------------------------------
    print(f"  [INFO] Model folder: {os.environ.get('HF_HOME')}")
    print("  ....   Loading the embedding model (first run downloads ~90 MB)...")
    try:
        from services import embeddings

        start = time.time()
        vector = embeddings.embed_texts(["ResearchLens setup check"])[0]
        report(len(vector) == 384, f"Embedding model works ({len(vector)} dims, {time.time() - start:.0f} s)")
    except Exception as exc:
        text = f"{type(exc).__name__}: {exc}"
        if "Permission" in text:
            fix = (f"Delete the folder {os.environ.get('HF_HOME')} and run this check again.\n"
                   "If it still fails, pause antivirus/OneDrive for that folder, or set HF_HOME to another folder in .env.")
        elif any(w in text for w in ("Connection", "resolve", "timed out", "SSL", "offline", "Proxy", "403")):
            fix = "The first run needs internet to download the model. Check your connection or proxy, then retry."
        else:
            fix = "Copy this whole output into the chat."
            traceback.print_exc()
        report(False, f"Embedding model failed: {text[:300]}", fix)

    # 6. Vector database ------------------------------------------------------------------
    try:
        from services import vector_store

        vector_store._get_collection()
        report(True, f"ChromaDB opens: {settings.chroma_dir()}")
    except Exception as exc:
        report(False, f"ChromaDB failed: {type(exc).__name__}: {str(exc)[:300]}",
               f"Stop any running server, delete the folder {settings.chroma_dir()}, and run this check again.")

    print()
    if problems:
        print(f"{problems} thing(s) to fix. Fix the [FIX ] lines above, then run  python check_setup.py  again.")
        return 1
    print("All good. Start the server with:  uvicorn main:app --reload")
    print("Then, in a second terminal:      python -m evaluation.security_demo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
