"""
ResearchLens backend entrypoint.

Run with:
    uvicorn main:app --reload

Then open http://localhost:8000/ for the web app, or
http://localhost:8000/docs for the API (register with POST /auth/register,
click "Authorize" to log in, and try the endpoints).
"""

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api import auth, query, search, upload

app = FastAPI(
    title="ResearchLens API",
    version="2.0.0",
    description=(
        "Research-paper analysis: grounded Q&A, comparison, research-gap "
        "discovery and trends. Register, then use Authorize to log in."
    ),
)

# Only the local frontend origin may call the API from a browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    # The web app loads nothing from other sites and runs no inline script,
    # so a strict policy costs nothing and blocks injected content. Not set
    # on /docs, which needs Swagger's own scripts.
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
    return response


app.include_router(auth.router)
app.include_router(upload.router)
app.include_router(search.router)
app.include_router(query.router)


STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def web_app():
    """The ResearchLens web app (a single page that calls this API)."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "service": "ResearchLens API"}
