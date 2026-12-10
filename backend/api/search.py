"""
ResearchLens - Semantic Search API

POST /search  (login required)

Retrieves the most relevant chunks from one or more of the user's papers
for a natural-language question such as "What dataset was used?".
Only the caller's own papers can be searched.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from services import audit, paper_store, vector_store
from services.auth import get_current_user
from services.rate_limit import rate_limit

router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000, description="Natural-language research question.")
    paper_ids: list[str] | None = Field(default=None, max_length=200, description="Papers to search; default all of yours.")
    top_k: int = Field(default=5, ge=1, le=20)


def resolve_paper_ids(requested: list[str] | None, owner_id: str) -> list[str]:
    """The caller's paper ids to use: all of them by default. Unknown ids,
    or ids belonging to another user, give a 404."""
    owned = paper_store.list_papers(owner_id)
    if not requested:
        if not owned:
            raise HTTPException(status_code=404, detail="Upload a paper first.")
        return list(owned)
    unknown = [pid for pid in requested if pid not in owned]
    if unknown:
        raise HTTPException(status_code=404, detail=f"Paper not found: {unknown[0]}")
    return list(dict.fromkeys(requested))


@router.post("/search", dependencies=[Depends(rate_limit("search"))])
async def search_papers(request: SearchRequest, user: dict = Depends(get_current_user)):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Search query cannot be empty.")
    paper_ids = resolve_paper_ids(request.paper_ids, user["user_id"])
    results = vector_store.search_multi(query=query, paper_ids=paper_ids, owner_id=user["user_id"], top_k=request.top_k)
    audit.log_event("search", user_id=user["user_id"], papers=len(paper_ids), results=len(results))
    return {
        "query": query,
        "paper_ids": paper_ids,
        "result_count": len(results),
        "results": results,
    }
