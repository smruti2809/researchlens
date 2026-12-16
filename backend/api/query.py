"""
Analysis endpoints (login required; each user only sees their own papers).

[Member 3] POST /query            citation-grounded Q&A over your papers
[Member 3] GET  /compare          papers using a given method, side by side
[Member 3] GET  /compare/all      every paper's main fields
[Member 3] GET  /trends           methods per year, emerging/declining, BERTopic
[Member 3] GET  /contradictions   method+dataset pairs with conflicting results
[Member 2] GET  /gaps             ranked research gaps (improved algorithm)
[Member 2] GET  /gaps/baseline    original frequency-based gaps, for comparison
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from api.search import resolve_paper_ids
from services import audit, comparison, gap_discovery, generation, paper_store, trend_analysis, vector_store
from services.auth import get_current_user
from services.rate_limit import rate_limit

router = APIRouter(tags=["analysis"])


def _embedder():
    """Sentence Transformers for semantic concept matching, or None if it
    is not installed (gap discovery then uses aliases and string rules)."""
    try:
        from services.embeddings import embed_texts

        embed_texts(["warm-up"])
        return embed_texts
    except Exception:
        return None


def _records(user: dict, paper_ids: list[str] | None = None) -> list[dict]:
    ids = resolve_paper_ids(paper_ids, user["user_id"]) if paper_ids else None
    return paper_store.records(user["user_id"], ids)


# ---------------------------------------------------------------------------
# Q&A
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    paper_ids: list[str] | None = Field(default=None, max_length=200, description="Default: all your papers.")
    top_k: int = Field(default=5, ge=1, le=15)


@router.post("/query", dependencies=[Depends(rate_limit("query"))])
async def query_papers(body: QueryRequest, user: dict = Depends(get_current_user)):
    """Answer a question from your papers, with [S#] citations to the
    retrieved passages. See `grounded` and `security` in the response."""
    paper_ids = resolve_paper_ids(body.paper_ids, user["user_id"])
    retrieved = vector_store.search_multi(body.question.strip(), paper_ids, owner_id=user["user_id"], top_k=body.top_k)
    result = generation.generate_answer(body.question.strip(), retrieved)
    audit.log_event(
        "query", user_id=user["user_id"], papers=len(paper_ids), chunks=len(retrieved),
        grounded=result["grounded"], sanitised_chunks=result["security"]["chunks_sanitised"],
        invalid_citations=len(result["invalid_citations"]),
    )
    return {"question": body.question.strip(), "paper_ids": paper_ids, **result}


# ---------------------------------------------------------------------------
# Comparison, trends, contradictions
# ---------------------------------------------------------------------------

@router.get("/compare", dependencies=[Depends(rate_limit("analysis"))])
async def compare_papers(
    method: str = Query(min_length=1, max_length=100, description="e.g. CNN"),
    paper_ids: list[str] | None = Query(default=None),
    user: dict = Depends(get_current_user),
):
    rows = comparison.compare(method, _records(user, paper_ids))
    return {"method": method, "papers": len(rows), "rows": rows}


@router.get("/compare/all", dependencies=[Depends(rate_limit("analysis"))])
async def compare_all(user: dict = Depends(get_current_user)):
    return {"rows": comparison.compare_all(_records(user))}


@router.get("/trends", dependencies=[Depends(rate_limit("analysis"))])
async def trends(
    topics: bool = Query(False, description="Also run BERTopic (slow; needs 30+ papers)."),
    user: dict = Depends(get_current_user),
):
    records = _records(user)
    result = {"summary": trend_analysis.trend_summary(records)}
    if topics:
        chunks = vector_store.owner_chunks(user["user_id"])
        result["topics"] = trend_analysis.topic_trends(records, docs=trend_analysis.passage_docs(records, chunks))
    return result


@router.get("/contradictions", dependencies=[Depends(rate_limit("analysis"))])
async def contradictions(
    spread: float = Query(5.0, ge=0, le=100, description="Percentage-point difference to flag."),
    user: dict = Depends(get_current_user),
):
    return {"flags": trend_analysis.check_contradictions(_records(user), spread)}


# ---------------------------------------------------------------------------
# Research gaps
# ---------------------------------------------------------------------------

@router.get("/gaps", dependencies=[Depends(rate_limit("analysis"))])
async def get_gaps(
    alpha: float | None = Query(None, ge=0, le=1, description="Lower threshold; default from corpus."),
    beta: float | None = Query(None, ge=0, le=1, description="Upper threshold; default from corpus."),
    low_percentile: float = Query(25, ge=0, le=100),
    high_percentile: float = Query(75, ge=0, le=100),
    top_k: int = Query(20, ge=1, le=100),
    semantic: bool = Query(True, description="Use embeddings for concept matching."),
    user: dict = Depends(get_current_user),
):
    records = _records(user)
    if not records:
        raise HTTPException(status_code=404, detail="Upload a paper first.")
    config = gap_discovery.GapConfig(
        alpha=alpha, beta=beta, low_percentile=low_percentile,
        high_percentile=high_percentile, top_k=top_k,
    )
    result = gap_discovery.find_gaps(records, config, _embedder() if semantic else None)
    audit.log_event("gaps", user_id=user["user_id"], papers=len(records), candidates=len(result["candidates"]))
    return result


@router.get("/gaps/baseline", dependencies=[Depends(rate_limit("analysis"))])
async def get_gaps_baseline(
    threshold: int = Query(1, ge=0, le=100, description="Flag combinations in at most this many papers."),
    user: dict = Depends(get_current_user),
):
    flagged = gap_discovery.frequency_baseline(_records(user), threshold)
    return {"method": "frequency baseline (Review-1)", "threshold": threshold, "flagged": flagged}
