"""
[Member 3] Trend and contradiction analysis.

* trend_summary()        - methods per publication year, and which methods
                           are emerging or declining (no ML; works on any corpus)
* topic_trends()         - BERTopic topics over time (optional: needs
                           `pip install bertopic` and roughly 30+ papers)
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


def topic_trends(records: list[dict], nr_bins: int = 5, embed_fn=None) -> dict:
    """BERTopic topics and their frequency over publication years.

    Embeddings come from the project's own Sentence Transformer
    (services.embeddings), so BERTopic does not load a second model.
    """
    docs, timestamps = [], []
    for rec in records:
        fields = as_record_fields(rec.get("fields"))
        text = " ".join([fields["title"], fields["problem"], *fields["results"], *fields["limitations"]]).strip()
        if text and fields["year"]:
            docs.append(text)
            timestamps.append(fields["year"])
    if len(docs) < MIN_PAPERS_FOR_TOPICS:
        return {"available": False,
                "reason": f"Topic modelling needs at least {MIN_PAPERS_FOR_TOPICS} papers with a year; found {len(docs)}."}
    try:
        from bertopic import BERTopic
    except ImportError:
        return {"available": False, "reason": "BERTopic is not installed (pip install bertopic)."}

    import numpy as np

    if embed_fn is None:
        from services.embeddings import embed_texts as embed_fn

    vectors = np.asarray(embed_fn(docs), dtype=float)
    model = BERTopic(min_topic_size=3, verbose=False)
    model.fit_transform(docs, embeddings=vectors)
    over_time = model.topics_over_time(docs, timestamps, nr_bins=min(nr_bins, len(set(timestamps))))
    info = model.get_topic_info()
    return {
        "available": True,
        "topics": [
            {"topic": int(row.Topic), "name": str(row.Name), "papers": int(row.Count)}
            for row in info.itertuples() if row.Topic != -1
        ],
        "over_time": [
            {"topic": int(row.Topic), "timestamp": str(row.Timestamp), "frequency": int(row.Frequency)}
            for row in over_time.itertuples() if row.Topic != -1
        ],
    }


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
