"""
ResearchLens backend entrypoint.

Run with:
    uvicorn main:app --reload
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api import upload

app = FastAPI(title="ResearchLens API")

# Allow the Vite dev server to call this API during local development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router)

# Anushka wires her router in here once query.py has real logic:
# from api import query
# app.include_router(query.router)


@app.get("/health")
def health():
    return {"status": "ok"}
