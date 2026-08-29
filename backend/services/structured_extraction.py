"""
[Smruti] Structured field extraction.

This is the "new service" from the redesign — extract_fields() turns raw
chunk text into a structured research record: problem, method, dataset,
metric, results, limitations, future_work.

Approach for 30%: prompt the LLM with the paper's abstract/intro/conclusion
text (cheap, small context) and ask for strict JSON back. A regex-based
section-heading fallback is included for when there's no LLM key configured
(useful for offline dev / demoing the pipeline without burning API calls).

Diya's, Anushka's, and Adiya's modules all consume the output of this file
via paper_id, so problem/method/dataset must be reliable by Day 4.
"""
from __future__ import annotations

import json
import os
import re
from typing import TypedDict

from dotenv import load_dotenv

load_dotenv()

REQUIRED_FIELDS = ("problem", "method", "dataset")
ALL_FIELDS = REQUIRED_FIELDS + ("metric", "results", "limitations", "future_work")


class StructuredFields(TypedDict, total=False):
    problem: str
    method: str
    dataset: str
    metric: str
    results: str
    limitations: str
    future_work: str


_EXTRACTION_PROMPT = """You are extracting structured metadata from a research paper's \
abstract, introduction, and conclusion text below.

Return ONLY a JSON object (no prose, no markdown fences) with these keys:
problem, method, dataset, metric, results, limitations, future_work.

If a field genuinely cannot be determined from the text, use an empty string \
for that field rather than guessing. Keep each value to one or two sentences.

TEXT:
{context}
"""


def extract_fields(context_text: str) -> StructuredFields:
    """Extract structured fields from paper context text (abstract/intro/conclusion).

    Tries the LLM path first; falls back to a lightweight heuristic if no
    API key is configured, so the rest of the pipeline is never blocked.

    Args:
        context_text: output of chunking.get_boundary_chunks_text().

    Returns:
        Dict with the fields in ALL_FIELDS (missing ones as empty strings).
    """
    api_key = os.getenv("LLM_API_KEY")
    if api_key:
        try:
            return _extract_fields_llm(context_text, api_key)
        except Exception:
            # Don't let an LLM/network hiccup block the demo — fall back.
            pass
    return _extract_fields_heuristic(context_text)


def _extract_fields_llm(context_text: str, api_key: str) -> StructuredFields:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    model = os.getenv("LLM_MODEL", "claude-sonnet-4-6")

    response = client.messages.create(
        model=model,
        max_tokens=500,
        messages=[
            {"role": "user", "content": _EXTRACTION_PROMPT.format(context=context_text)}
        ],
    )
    raw = "".join(block.text for block in response.content if block.type == "text")
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    parsed = json.loads(raw)
    return {field: str(parsed.get(field, "")) for field in ALL_FIELDS}


def _extract_fields_heuristic(context_text: str) -> StructuredFields:
    """Regex/section-heading fallback — crude but keeps the pipeline runnable
    without an API key. Looks for common heading words and grabs the
    following sentence or two.
    """
    fields: StructuredFields = {field: "" for field in ALL_FIELDS}

    patterns = {
        "method": r"(?:method|approach|model)s?[:\-]?\s+(.{20,200}?)(?:\.|$)",
        "dataset": r"(?:dataset|corpus|benchmark)s?[:\-]?\s+(.{10,150}?)(?:\.|$)",
        "limitations": r"(?:limitation)s?[:\-]?\s+(.{10,200}?)(?:\.|$)",
        "future_work": r"(?:future work)[:\-]?\s+(.{10,200}?)(?:\.|$)",
    }
    for field, pattern in patterns.items():
        match = re.search(pattern, context_text, re.IGNORECASE)
        if match:
            fields[field] = match.group(1).strip()

    # "problem" is the hardest to regex reliably — take the first sentence
    # of the text as a rough stand-in so the field isn't empty at 30%.
    first_sentence = context_text.strip().split(".")[0]
    if first_sentence:
        fields["problem"] = first_sentence.strip()[:200]

    return fields


def has_required_fields(fields: StructuredFields) -> bool:
    """True if problem/method/dataset (the 30% Must fields) are all non-empty."""
    return all(fields.get(f, "").strip() for f in REQUIRED_FIELDS)
