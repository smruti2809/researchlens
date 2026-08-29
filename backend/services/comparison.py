"""
[Diya] Cross-paper comparison — STUB.

Aggregates Smruti's structured fields (via paper_store) across papers into a
comparison table — evidence aggregation, not raw retrieval.
"""
from __future__ import annotations


def compare(method_name: str, paper_ids: list[str]) -> list[dict]:
    """Return [{paper_id, dataset, performance, year}, ...] for papers in
    paper_ids that used `method_name`.

    TODO(Diya): pull structured fields via
    services.paper_store.get_paper(paper_id)["fields"], filter/aggregate.
    """
    raise NotImplementedError("Diya: implement comparison aggregation here.")
