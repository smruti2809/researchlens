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


def extractive_answer(question: str, sources: list[dict], max_sentences: int = 3) -> str:
    """No-LLM fallback: the source sentences sharing the most words with
    the question, each cited. Cannot hallucinate, but cannot synthesise."""
    q_words = _content_words(question)
    scored = []
    for source in sources:
        for sentence in split_sentences(source["text"]):
            sentence = sentence.replace(injection_guard.REMOVED_MARKER, "").strip()
            if len(sentence) < 15:
                continue
            overlap = len(q_words & _content_words(sentence))
            if overlap:
                scored.append((overlap, -len(scored), sentence, source["ref"]))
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
