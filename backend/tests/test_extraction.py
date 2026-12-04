"""[Member 1] Structured extraction v2 (heuristic path, no API key)."""
from __future__ import annotations

from services import structured_extraction as se
from tests.conftest import PAPER_TEXT

TEXT = "\n".join(PAPER_TEXT)


def test_lists_evidence_and_year():
    fields = se.extract_fields(TEXT, TEXT)
    assert fields["extractor"] == "heuristic"
    assert fields["year"] == 2023
    assert "CNN" in fields["methods"]
    assert "ChestX-ray14" in fields["datasets"]
    assert "Medical imaging" in fields["tasks"]
    assert {"Accuracy", "F1"} <= set(fields["metrics"])
    assert any("computational cost" in s for s in fields["limitations"])
    assert any("future work" in s.lower() for s in fields["future_work"])
    assert any("94.1%" in s for s in fields["results"])
    assert fields["problem"].startswith("We propose")
    # Every piece of evidence is real text from the paper.
    flat = " ".join(TEXT.split())
    for items in fields["evidence"].values():
        for item in items:
            assert item["text"].rstrip("…") in flat or item["text"].rstrip("…")[:80] in flat
    assert se.has_required_fields(fields)


def test_acronyms_do_not_match_inside_words():
    fields = se.extract_fields("The inner layers were ragged. We trained on Kaggle data.")
    assert "Named entity recognition" not in fields["tasks"]
    assert "RAG" not in fields["methods"]


def test_v1_records_are_upgraded():
    v1 = {"problem": "p", "method": "CNN; LSTM", "dataset": "MNIST", "metric": "", "limitations": "Slow."}
    out = se.as_record_fields(v1)
    assert out["methods"] == ["CNN", "LSTM"]
    assert out["datasets"] == ["MNIST"]
    assert out["limitations"] == ["Slow."]
