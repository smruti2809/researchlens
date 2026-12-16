"""
[Member 3] Trend and contradiction analysis.

* trend_summary()        - methods per publication year, and which methods
                           are emerging or declining (no ML; works on any corpus)
* topic_trends()         - BERTopic topics over the passages, with each
                           topic's share per year (optional: needs bertopic,
                           see requirements.txt, and 30+ papers)
* trend_signal()         - per-concept 0..1 recency score
* check_contradictions() - same method + dataset reported with very
                           different % results by different papers
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from services import vocab
from services.structured_extraction import as_record_fields

MIN_PAPERS_FOR_TOPICS = 30


def _canonical_methods(fields: dict) -> list[str]:
    return list(dict.fromkeys(vocab.canonical("methods", m) or m for m in fields["methods"]))


def trend_summary(records: list[dict]) -> dict:
    by_year: dict[int, Counter] = defaultdict(Counter)
    without_year = 0
    for rec in records:
        fields = as_record_fields(rec.get("fields"))
        if fields["year"] is None:
            without_year += 1
            continue
        for method in _canonical_methods(fields):
            by_year[fields["year"]][method] += 1

    years = sorted(by_year)
    emerging, declining = [], []
    if len(years) >= 2:
        middle = years[len(years) // 2]
        early = Counter(); late = Counter()
        for year in years:
            (late if year >= middle else early).update(by_year[year])
        early_total = sum(early.values()) or 1
        late_total = sum(late.values()) or 1
        for method in set(early) | set(late):
            change = late[method] / late_total - early[method] / early_total
            entry = {"method": method, "share_change": round(change, 3),
                     "early_papers": early[method], "late_papers": late[method]}
            if change > 0.05:
                emerging.append(entry)
            elif change < -0.05:
                declining.append(entry)
        emerging.sort(key=lambda e: -e["share_change"])
        declining.sort(key=lambda e: e["share_change"])

    return {
        "years": {str(y): dict(by_year[y].most_common()) for y in years},
        "papers_without_year": without_year,
        "emerging": emerging,
        "declining": declining,
    }


def trend_signal(records: list[dict]) -> dict[str, float]:
    """For each method: mean position of its papers in the corpus's year
    range (0 = oldest, 1 = newest)."""
    years = {}
    for rec in records:
        y = as_record_fields(rec.get("fields"))["year"]
        if y:
            years[rec["paper_id"]] = y
    if not years:
        return {}
    lo, hi = min(years.values()), max(years.values())
    positions: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        if rec["paper_id"] not in years:
            continue
        pos = 0.5 if hi == lo else (years[rec["paper_id"]] - lo) / (hi - lo)
        for method in _canonical_methods(as_record_fields(rec.get("fields"))):
            positions[method].append(pos)
    return {m: round(sum(p) / len(p), 3) for m, p in positions.items()}


def _record_docs(records: list[dict]) -> list[dict]:
    """One short text per paper (used when passages are not available)."""
    out = []
    for rec in records:
        fields = as_record_fields(rec.get("fields"))
        text = " ".join([fields["title"], fields["problem"], *fields["results"], *fields["limitations"]]).strip()
        if text and fields["year"]:
            out.append({"text": text, "year": fields["year"], "paper_id": rec["paper_id"]})
    return out


_REFERENCE_HINT = re.compile(r"arxiv preprint|\bin proc|proceedings|\bet al\.,|\b(cvpr|iccv|eccv|neurips|nips|icml|iclr)\b", re.I)


def passage_docs(records: list[dict], chunks: list[dict]) -> list[dict]:
    """Passages (vector-store chunks) as topic-model documents, dated by
    their paper's year. Reference-list chunks are left out: they would form
    a topic of author names and venues."""
    years = {r["paper_id"]: as_record_fields(r.get("fields"))["year"] for r in records}
    out = []
    for c in chunks:
        pid = (c.get("metadata") or {}).get("paper_id")
        year = years.get(pid)
        text = c.get("text") or ""
        if year and len(text.split()) >= 50 and len(_REFERENCE_HINT.findall(text)) < 4:
            out.append({"text": text, "year": year, "paper_id": pid})
    return out


def _fit_topics(texts: list[str], vectors, seed: int, min_topic_size: int):
    from bertopic import BERTopic
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    umap_model = UMAP(n_neighbors=min(15, len(texts) - 1), n_components=5, min_dist=0.0,
                      metric="cosine", random_state=seed)
    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2))
    model = BERTopic(umap_model=umap_model, vectorizer_model=vectorizer,
                     min_topic_size=min_topic_size, verbose=False)
    topics, _ = model.fit_transform(texts, embeddings=vectors)
    return model, topics


def topic_trends(records: list[dict], nr_bins: int = 5, embed_fn=None, docs: list[dict] | None = None,
                 seed: int = 42, stability_seeds: tuple[int, ...] = ()) -> dict:
    """BERTopic topics and each topic's share of the passages per year.

    docs: [{"text", "year", "paper_id"}], normally passages from
    passage_docs(); without it, one short text per paper (too few for good
    topics on a small corpus). Embeddings come from the project's own
    Sentence Transformer, so BERTopic does not load a second model. UMAP is
    seeded, so the same corpus gives the same topics. stability_seeds: re-fit
    with other seeds and report agreement (adjusted Rand index)."""
    docs = docs if docs is not None else _record_docs(records)
    papers = {d["paper_id"] for d in docs}
    if len(papers) < MIN_PAPERS_FOR_TOPICS:
        return {"available": False,
                "reason": f"Topic modelling needs at least {MIN_PAPERS_FOR_TOPICS} papers with a year; found {len(papers)}."}
    try:
        import bertopic  # noqa: F401
    except ImportError:
        return {"available": False,
                "reason": 'BERTopic is not installed (pip install bertopic==0.17.4 "umap-learn<0.6" "numpy<2").'}

    import numpy as np

    if embed_fn is None:
        from services.embeddings import embed_texts as embed_fn

    texts = [d["text"] for d in docs]
    vectors = np.asarray(embed_fn(texts), dtype=float)
    min_size = max(5, len(texts) // 40)
    model, topics = _fit_topics(texts, vectors, seed, min_size)

    years = sorted({d["year"] for d in docs})
    per_year = Counter(d["year"] for d in docs)
    found = sorted(t for t in set(topics) if t != -1)
    middle = years[len(years) // 2] if years else None
    result_topics = []
    for t in found:
        members = [d for d, k in zip(docs, topics) if k == t]
        share = {str(y): round(sum(1 for d in members if d["year"] == y) / per_year[y], 3) for y in years}
        early = [d for d in docs if d["year"] < middle]
        late = [d for d in docs if d["year"] >= middle]
        early_share = sum(1 for d in members if d["year"] < middle) / (len(early) or 1)
        late_share = sum(1 for d in members if d["year"] >= middle) / (len(late) or 1)
        result_topics.append({
            "topic": int(t),
            "words": [w for w, _ in (model.get_topic(t) or [])[:8]],
            "passages": len(members),
            "papers": len({d["paper_id"] for d in members}),
            "share_by_year": share,
            "share_change": round(late_share - early_share, 3),
        })
    result_topics.sort(key=lambda x: -x["passages"])

    out = {
        "available": True, "seed": seed, "documents": len(texts), "papers": len(papers),
        "outlier_passages": int(sum(1 for t in topics if t == -1)),
        "years": years, "passages_per_year": {str(y): per_year[y] for y in years},
        "split_year": middle, "topics": result_topics,
    }
    if stability_seeds:
        from sklearn.metrics import adjusted_rand_score

        out["stability"] = [
            {"seed": s2, "adjusted_rand_index": round(float(adjusted_rand_score(topics, _fit_topics(texts, vectors, s2, min_size)[1])), 3)}
            for s2 in stability_seeds
        ]
    return out


_PERCENT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s?%")


def check_contradictions(records: list[dict], spread_threshold: float = 5.0) -> list[dict]:
    """Flag method + dataset pairs whose reported % results differ by more
    than spread_threshold points between papers. A flag means "needs a
    human look" (different metrics or settings can explain it), not proof
    of a contradiction."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        fields = as_record_fields(rec.get("fields"))
        values = [float(v) for r in fields["results"] for v in _PERCENT.findall(r) if float(v) <= 100]
        if not values:
            continue
        for method in _canonical_methods(fields):
            for dataset in fields["datasets"]:
                groups[(method, vocab.canonical("datasets", dataset) or dataset)].append(
                    {"paper_id": rec["paper_id"], "values": values, "results": fields["results"][:2]}
                )
    flags = []
    for (method, dataset), entries in groups.items():
        if len({e["paper_id"] for e in entries}) < 2:
            continue
        best = [max(e["values"]) for e in entries]
        spread = max(best) - min(best)
        if spread > spread_threshold:
            flags.append({"method": method, "dataset": dataset, "spread_points": round(spread, 2),
                          "papers": entries, "note": "Check metric and setup before calling this a contradiction."})
    flags.sort(key=lambda f: -f["spread_points"])
    return flags
