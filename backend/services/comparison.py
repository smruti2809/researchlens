"""
[Member 3] Cross-paper comparison.

Builds a comparison table from structured records (evidence aggregation,
not raw retrieval). Method names are matched through the shared alias
vocabulary, so "CNN", "CNNs" and "convolutional neural network" all match.
"""
from __future__ import annotations

from services import vocab
from services.structured_extraction import as_record_fields


def _same_method(query: str, candidate: str) -> bool:
    cq = vocab.canonical("methods", query) or vocab.simple_key(query)
    cc = vocab.canonical("methods", candidate) or vocab.simple_key(candidate)
    return cq == cc


def compare(method_name: str, records: list[dict]) -> list[dict]:
    """One row per paper that used method_name."""
    rows = []
    for rec in records:
        fields = as_record_fields(rec.get("fields"))
        if not any(_same_method(method_name, m) for m in fields["methods"]):
            continue
        rows.append({
            "paper_id": rec["paper_id"],
            "filename": rec.get("filename"),
            "title": fields["title"],
            "year": fields["year"],
            "methods": fields["methods"],
            "datasets": fields["datasets"],
            "metrics": fields["metrics"],
            "results": fields["results"],
            "limitations": fields["limitations"],
        })
    rows.sort(key=lambda r: (r["year"] is None, r["year"] or 0, r["paper_id"]))
    return rows


def compare_all(records: list[dict]) -> list[dict]:
    """A side-by-side table of every paper's main fields."""
    table = []
    for rec in records:
        fields = as_record_fields(rec.get("fields"))
        table.append({
            "paper_id": rec["paper_id"],
            "filename": rec.get("filename"),
            "title": fields["title"],
            "year": fields["year"],
            "problem": fields["problem"],
            "methods": fields["methods"],
            "datasets": fields["datasets"],
            "metrics": fields["metrics"],
            "results": fields["results"][:2],
            "limitations": fields["limitations"][:2],
        })
    return table
