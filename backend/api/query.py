"""
[Anushka] Query/RAG endpoint — STUB.

Wire this into main.py once implemented:
    from api import query
    app.include_router(query.router)
"""
from __future__ import annotations

from fastapi import APIRouter

router = APIRouter()


@router.post("/query")
async def query_papers(question: str, paper_ids: list[str]):
    """Single- or multi-paper grounded Q&A.

    TODO(Anushka):
      1. retrieved = services.vector_store.search_multi(question, paper_ids)
      2. return services.generation.generate_answer(question, retrieved)
    """
    raise NotImplementedError("Anushka: implement the query endpoint here.")


@router.get("/compare")
async def compare_papers(method_name: str, paper_ids: list[str]):
    """TODO(Diya/Anushka): call services.comparison.compare(...)."""
    raise NotImplementedError("Wire up services.comparison.compare here.")


@router.get("/gaps")
async def get_gaps():
    """TODO(Anushka): call services.gap_discovery.find_gaps(...) over all
    stored papers and return the flagged, phrased results."""
    raise NotImplementedError("Anushka: implement the gaps endpoint here.")
