"""
[Anushka] Automated research-gap discovery — STUB.

Groups Smruti's structured fields by (method, dataset), counts papers per
combination, flags low-coverage ones, then uses the LLM only to phrase the
result — the counting logic itself must NOT be invented by the LLM.
"""
from __future__ import annotations


def find_gaps(structured_records: list[dict], threshold: int = 1) -> list[dict]:
    """Return [{method, dataset, paper_count, flag}, ...] for combinations
    with paper_count <= threshold.

    TODO(Anushka):
      1. Group records (from services.paper_store.list_papers()) by
         (fields["method"], fields["dataset"]).
      2. Count papers per group with collections.Counter or itertools.groupby.
      3. Flag groups where count <= threshold as "underexplored".
    """
    raise NotImplementedError("Anushka: implement gap counting logic here.")


def phrase_gap_statement(gap: dict) -> str:
    """Turn one flagged gap dict into a one-sentence research-opportunity
    statement using services.prompts.GAP_STATEMENT_PROMPT.
    """
    raise NotImplementedError("Anushka: implement LLM phrasing here.")
