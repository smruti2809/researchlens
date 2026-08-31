"""
ResearchLens - Semantic Search API

POST /search

Allows the user to ask something like:

"What dataset was used?"

and retrieves the most relevant chunks from one
or multiple research papers.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services import vector_store


router = APIRouter()


class SearchRequest(BaseModel):

    query: str = Field(
        min_length=1,
        description="Natural-language research question.",
    )

    paper_ids: list[str] = Field(
        min_length=1,
        description="Papers to search.",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )


@router.post("/search")
async def search_papers(
    request: SearchRequest,
):

    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Search query cannot be empty.",
        )

    results = vector_store.search_multi(
        query=query,
        paper_ids=request.paper_ids,
        top_k=request.top_k,
    )

    return {
        "query": query,

        "paper_ids": request.paper_ids,

        "result_count": len(results),

        "results": results,
    }