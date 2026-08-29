"""
[Adiya] Trend + contradiction analysis — STUB.

Simple grouping/counting logic, no ML needed for 30%.
"""
from __future__ import annotations


def trend_summary(structured_records: list[dict]) -> dict:
    """Return {year: [methods, ...], ...} for the Insights page chart.

    TODO(Adiya): if structured fields include a year, group methods by year.
    If year isn't extracted yet, coordinate with Smruti on adding it as a field.
    """
    raise NotImplementedError("Adiya: implement trend grouping here.")


def check_contradictions(comparison_table: list[dict]) -> list[dict]:
    """Return [{method, dataset, papers, spread}, ...] where two+ papers
    report the same method+dataset with a meaningfully different metric
    value (simple threshold check, not full statistical analysis at 30%).

    TODO(Adiya): consume services.comparison.compare() output.
    """
    raise NotImplementedError("Adiya: implement contradiction flagging here.")
