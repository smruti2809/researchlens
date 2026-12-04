"""
ResearchLens backend entrypoint.

Run with:
    uvicorn main:app --reload

Then open http://localhost:8000/docs, register with POST /auth/register,
click "Authorize" to log in, and try the endpoints.
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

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
    return response


app.include_router(auth.router)
app.include_router(upload.router)
app.include_router(search.router)
app.include_router(query.router)


@app.get("/health")
def health():
    return {"status": "ok", "service": "ResearchLens API"}
