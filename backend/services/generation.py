"""
[Member 3] Citation-grounded RAG answer generation.

    retrieved chunks
      -> injection_guard.sanitise() on every chunk         (defence 1)
      -> delimited prompt with <source id="S1"> tags         (defence 2)
      -> LLM answer, or an extractive answer if no API key
      -> output validation                                   (defence 3):
           * every [S#] citation must be a source we sent
           * invented citations are removed and reported
           * an answer with no valid citation is marked grounded = False
           * instruction-like text in the answer itself is flagged

Returns:
    {
      "answer": str, "mode": "llm" | "extractive",
      "grounded": bool,
      "sources": [{"ref", "chunk_id", "paper_id", "text", "injection_flags"}],
      "citations": ["S1", ...], "invalid_citations": ["S9", ...],
      "security": {"chunks_sanitised": int, "patterns": [...], "answer_flags": [...]}
    }
"""
from __future__ import annotations

import re
from typing import Callable

from services import injection_guard, prompts, settings
from services.structured_extraction import split_sentences

LLMCall = Callable[[str, str], str]  # (system_prompt, user_message) -> text

_CITATION = re.compile(r"\[S(\d+)\]")

_STOPWORDS = set(
    "a an the of in on for to and or is are was were be been what which who how why when where "
    "does do did this that these those with by from as at it its paper papers used use using "
    "about into than then there their they them we our you your can could should would".split()
)


def build_sources(retrieved_chunks: list[dict], sanitise: bool = True) -> list[dict]:
    sources = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        if sanitise:
            clean, flags = injection_guard.sanitise(chunk.get("text", ""))
        else:
            clean, flags = chunk.get("text", ""), []
        sources.append({
            "ref": f"S{i}",
            "chunk_id": chunk.get("chunk_id"),
            "paper_id": (chunk.get("metadata") or {}).get("paper_id"),
            "text": clean,
            "injection_flags": flags,
        })
    return sources


def build_prompt(question: str, sources: list[dict]) -> str:
    blocks = "\n\n".join(
        prompts.SOURCE_TEMPLATE.format(ref=s["ref"], paper_id=s["paper_id"], text=s["text"])
        for s in sources
    )
    return prompts.RAG_USER_TEMPLATE.format(sources=blocks, question=question)


def _anthropic_call(system: str, user_message: str) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=settings.llm_api_key())
    response = client.messages.create(
        model=settings.llm_model(),
        max_tokens=700,
        system=system,
        messages=[{"role": "user", "content": user_message}],
    )
    return "".join(block.text for block in response.content if block.type == "text").strip()


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9\-]+", text.lower()) if w not in _STOPWORDS and len(w) > 2}


_EXPECTS_NUMBER = re.compile(
    r"\b(how (many|much|long|deep|fast|large|big)|accuracy|error|rate|size|fraction|percentage|"
    r"score|miou|ap|top-1|top-5|parameters|speed|fps|layers)\b", re.I)
_REFERENCE_LIKE = re.compile(
    r"arxiv preprint|\bin proc\b|\bproceedings\b|\bpp\.\s*\d|^\s*\[\d+\]|"
    r"\bet al\.,.{0,80}\b(19|20)\d\d\b|\b(cvpr|iccv|eccv|neurips|nips|icml|iclr),?\s*(19|20)\d\d", re.I)


def _is_prose(sentence: str) -> bool:
    """Leave out what a reader would not quote as an answer: title and
    author blocks, table rows, reference-list entries, run-on fragments."""
    words = sentence.split()
    if not 6 <= len(words) <= 60 or "@" in sentence:
        return False
    if _REFERENCE_LIKE.search(sentence):
        return False
    symbols = sum(1 for ch in sentence if not (ch.isalpha() or ch.isspace()))
    if symbols / max(len(sentence), 1) > 0.2:
        return False   # tables: numbers and symbols, few words
    capitalised = sum(1 for w in words if w[:1].isupper())
    return capitalised / len(words) < 0.5   # title / author / affiliation lines


def extractive_answer(question: str, sources: list[dict], max_sentences: int = 3) -> str:
    """No-LLM fallback: the source sentences that best match the question,
    each cited. Cannot hallucinate, but cannot synthesise.

    A question word counts more when few retrieved sentences contain it
    (inverse document frequency), so "RoIAlign" outweighs "layer". A sentence
    with a number gets a small bonus when the question asks for one."""
    q_words = _content_words(question)
    candidates = []
    for rank, source in enumerate(sources):
        for sentence in split_sentences(source["text"]):
            sentence = sentence.replace(injection_guard.REMOVED_MARKER, "").strip()
            if len(sentence) >= 15:
                candidates.append((rank, sentence, source["ref"], _content_words(sentence)))
    prose = [c for c in candidates if _is_prose(c[1])]
    pool = prose or candidates
    if not pool:
        return prompts.NO_ANSWER

    import math

    n = len(pool)
    df = {w: sum(1 for c in pool if w in c[3]) for w in q_words}
    weight = {w: 1.0 + math.log((n + 1) / (df[w] + 1)) for w in q_words}
    wants_number = bool(_EXPECTS_NUMBER.search(question))
    scored = []
    for i, (rank, sentence, ref, words) in enumerate(pool):
        matched = q_words & words
        if not matched:
            continue
        score = sum(weight[w] for w in matched)
        if wants_number and re.search(r"\d", sentence):
            score += 1.0
        score += 0.2 / (rank + 1)   # slight preference for better-ranked passages
        scored.append((score, -i, sentence, ref))
    if not scored:
        return prompts.NO_ANSWER
    scored.sort(reverse=True)
    picked = scored[:max_sentences]
    return " ".join(f"{sentence} [{ref}]" for _, _, sentence, ref in picked)


def validate_citations(answer: str, sources: list[dict]) -> tuple[str, list[str], list[str]]:
    """Remove citations to sources we did not send.
    Returns (cleaned answer, valid refs, invalid refs)."""
    allowed = {s["ref"] for s in sources}
    valid, invalid = [], []
    for num in _CITATION.findall(answer):
        ref = f"S{num}"
        (valid if ref in allowed else invalid).append(ref)
    cleaned = _CITATION.sub(lambda m: m.group(0) if f"S{m.group(1)}" in allowed else "", answer)
    return re.sub(r"\s{2,}", " ", cleaned).strip(), list(dict.fromkeys(valid)), list(dict.fromkeys(invalid))


def generate_answer(
    question: str,
    retrieved_chunks: list[dict],
    llm_call: LLMCall | None = None,
    sanitise: bool = True,
    max_distance: float | None = None,
) -> dict:
    """sanitise=False switches the input guard off - only for the
    evaluation script, which measures the defence with and without it."""
    sources = build_sources(retrieved_chunks, sanitise)
    patterns = sorted({p for s in sources for p in s["injection_flags"]})
    security = {
        "chunks_sanitised": sum(1 for s in sources if s["injection_flags"]),
        "patterns": patterns,
        "answer_flags": [],
    }

    if not sources:
        return {"answer": prompts.NO_ANSWER, "mode": "none", "grounded": False, "sources": [],
                "citations": [], "invalid_citations": [], "security": security}

    cutoff = settings.max_answer_distance() if max_distance is None else max_distance
    distances = [c["distance"] for c in retrieved_chunks if isinstance(c.get("distance"), (int, float))]
    if cutoff is not None and distances and min(distances) > cutoff:
        # Even the closest passage is far from the question: the papers do
        # not cover it. Refuse instead of quoting unrelated text.
        return {"answer": prompts.NO_ANSWER, "mode": "none", "grounded": False, "sources": sources,
                "citations": [], "invalid_citations": [], "security": security,
                "refused": "no passage close enough to the question"}

    if llm_call is None and settings.llm_api_key():
        llm_call = _anthropic_call

    if llm_call is not None:
        mode = "llm"
        try:
            raw = llm_call(prompts.RAG_SYSTEM_PROMPT, build_prompt(question, sources))
        except Exception:
            mode, raw = "extractive", extractive_answer(question, sources)
    else:
        mode, raw = "extractive", extractive_answer(question, sources)

    answer, citations, invalid = validate_citations(raw, sources)
    security["answer_flags"] = injection_guard.scan(answer)
    no_answer = answer.strip() == prompts.NO_ANSWER
    grounded = bool(citations) and not security["answer_flags"]
    if not grounded and not no_answer:
        answer = (
            "Warning: this answer could not be verified against the sources "
            "and should not be trusted.\n\n" + answer
        )

    return {
        "answer": answer,
        "mode": mode,
        "grounded": grounded or no_answer,
        "sources": sources,
        "citations": citations,
        "invalid_citations": invalid,
        "security": security,
    }
