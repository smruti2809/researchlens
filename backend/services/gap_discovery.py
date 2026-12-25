"""
[Member 2] Research-gap discovery.

Adapts graph-based double-thresholding (from the MDPI source paper - add the
full citation in the report) and adds two components of our own:

    records (from paper_store)
      -> B. semantic concept normalisation      [ours]
      -> C. weighted concept co-occurrence graph [source paper]
      -> D. double-thresholding (alpha, beta)    [source paper]
      -> E. evidence-based ranking               [ours]
      -> ranked candidate gaps with supporting passages

    M(i, j) = (papers containing both i and j) / (total papers)
    keep a pair when  alpha <= M(i, j) <= beta
    S = w1*N + w2*L + w3*F + w4*T

frequency_baseline() is the original Review-1 method, kept for evaluation.

Everything is deterministic and needs no LLM. Semantic matching uses an
embedding function if one is passed (the API passes Sentence Transformers);
without one, only the alias dictionary and string rules are used.
"""
from __future__ import annotations

import itertools
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

import networkx as nx
import numpy as np

from services import vocab
from services.structured_extraction import as_record_fields

EmbedFn = Callable[[list[str]], list[list[float]]]

CONCEPT_FIELDS = ("methods", "datasets", "tasks")


@dataclass
class GapConfig:
    # D. Thresholds. None = derive from the corpus with the percentiles below.
    alpha: float | None = None
    beta: float | None = None
    low_percentile: float = 25.0
    high_percentile: float = 75.0
    # B. Semantic normalisation.
    similarity_threshold: float = 0.85
    # E. Ranking weights for N, L, F, T.
    weights: tuple[float, float, float, float] = (0.4, 0.2, 0.2, 0.2)
    evidence_saturation: int = 2  # this many supporting papers gives a full L or F score
    semantic_evidence_threshold: float = 0.5
    # C. Which concept-type pairs become graph edges.
    pair_types: frozenset = field(
        default_factory=lambda: frozenset(
            {("dataset", "method"), ("method", "task"), ("method", "method"), ("dataset", "task")}
        )
    )
    top_k: int = 20
    # Feasibility: each concept must appear in at least this many papers.
    # A pair whose concepts only exist in one paper just describes that paper.
    min_concept_papers: int = 2
    # Below this many papers the thresholds are not meaningful (a warning is added).
    min_papers_for_results: int = 20
    # Umbrella concepts: a concept in more than this fraction of papers (e.g.
    # "Transformer" in 20 of 32) pairs with everything by chance, so it is
    # not used in gap candidates. Reported in the response.
    max_concept_fraction: float = 0.5
    # A gap must be rarer than chance: candidates need novelty N >= this.
    min_novelty: float = 0.2


# ---------------------------------------------------------------------------
# B. Semantic concept normalisation
# ---------------------------------------------------------------------------

def _clean_display(term: str) -> str:
    return re.sub(r"\s+", " ", term).strip(" .,;:")


def _digits(term: str) -> set[str]:
    return set(re.findall(r"\d+", term))


def validate_merge(field_name: str, a: str, b: str) -> bool:
    """Guard against merging different concepts that embed close together.

    * Different version numbers never merge (CIFAR-10 vs CIFAR-100,
      ResNet-50 vs ResNet-101, GPT-3 vs GPT-4).
    * Two different known vocabulary concepts never merge (CNN vs ViT).
    """
    if _digits(a) != _digits(b):
        return False
    ca, cb = vocab.canonical(field_name, a), vocab.canonical(field_name, b)
    if ca and cb and ca != cb:
        return False
    return True


def normalise_concepts(
    records: list[dict],
    embed_fn: EmbedFn | None = None,
    similarity_threshold: float = 0.85,
) -> tuple[dict[tuple[str, str], str], list[dict]]:
    """Map every (field, raw term) to a canonical concept name.

    Steps: 1) alias dictionary, 2) case/plural/punctuation folding,
    3) embedding cosine similarity >= threshold, 4) validate_merge().

    Returns (mapping, merges) where merges lists every non-trivial merge
    so it can be reviewed and reported.
    """
    mapping: dict[tuple[str, str], str] = {}
    merges: list[dict] = []

    for field_name in CONCEPT_FIELDS:
        counts: Counter = Counter()
        for rec in records:
            for term in as_record_fields(rec.get("fields"))[field_name]:
                counts[term] += 1

        # Steps 1-2: alias dictionary, then simple string folding.
        by_key: dict[str, str] = {}
        first_pass: dict[str, str] = {}
        for term, _ in counts.most_common():
            canon = vocab.canonical(field_name, term)
            if canon is None:
                key = vocab.simple_key(term)
                canon = by_key.setdefault(key, _clean_display(term))
            first_pass[term] = canon
            if vocab.simple_key(term) != vocab.simple_key(canon):
                merges.append({"field": field_name, "from": term, "to": canon, "rule": "alias"})

        # Steps 3-4: embedding similarity between the remaining names.
        names = list(dict.fromkeys(first_pass.values()))
        final = {name: name for name in names}
        if embed_fn and len(names) > 1:
            name_counts = Counter()
            for term, canon in first_pass.items():
                name_counts[canon] += counts[term]
            ordered = sorted(names, key=lambda n: (-name_counts[n], n))
            vectors = np.asarray(embed_fn(ordered), dtype=float)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1, norms)
            representatives: list[int] = []
            for i, name in enumerate(ordered):
                best, best_sim = None, similarity_threshold
                for r in representatives:
                    sim = float(vectors[i] @ vectors[r])
                    if sim >= best_sim and validate_merge(field_name, name, ordered[r]):
                        best, best_sim = r, sim
                if best is None:
                    representatives.append(i)
                else:
                    final[name] = ordered[best]
                    merges.append({
                        "field": field_name, "from": name, "to": ordered[best],
                        "rule": "embedding", "similarity": round(best_sim, 3),
                    })

        for term, canon in first_pass.items():
            mapping[(field_name, term)] = final[canon]

    return mapping, merges


# ---------------------------------------------------------------------------
# C. Weighted concept co-occurrence graph
# ---------------------------------------------------------------------------

def paper_concepts(record: dict, mapping: dict) -> set[tuple[str, str]]:
    """The set of (type, canonical name) concepts in one paper."""
    fields = as_record_fields(record.get("fields"))
    concepts = set()
    for field_name in CONCEPT_FIELDS:
        for term in fields[field_name]:
            name = mapping.get((field_name, term), _clean_display(term))
            concepts.add((vocab.FIELD_TYPES[field_name], name))
    return concepts


def node_id(concept: tuple[str, str]) -> str:
    return f"{concept[0]}:{concept[1]}"


def build_concept_graph(records: list[dict], mapping: dict, config: GapConfig | None = None) -> nx.Graph:
    """Nodes = concepts, edges = co-occurrence in the same paper,
    edge weight M(i, j) = papers containing both / total papers."""
    config = config or GapConfig()
    graph = nx.Graph(total_papers=len(records))
    total = max(len(records), 1)
    for rec in records:
        pid = rec["paper_id"]
        concepts = sorted(paper_concepts(rec, mapping))
        for concept in concepts:
            nid = node_id(concept)
            if nid not in graph:
                graph.add_node(nid, type=concept[0], name=concept[1], papers=set())
            graph.nodes[nid]["papers"].add(pid)
        for a, b in itertools.combinations(concepts, 2):
            if tuple(sorted((a[0], b[0]))) not in config.pair_types:
                continue
            if vocab.same_family(a[1], b[1]):
                continue  # ViT + Transformer is one idea and its family, not a gap
            u, v = node_id(a), node_id(b)
            if not graph.has_edge(u, v):
                graph.add_edge(u, v, papers=set())
            graph.edges[u, v]["papers"].add(pid)
    for u, v, data in graph.edges(data=True):
        data["weight"] = len(data["papers"]) / total
    return graph


# ---------------------------------------------------------------------------
# D. Double-thresholding
# ---------------------------------------------------------------------------

def compute_thresholds(graph: nx.Graph, config: GapConfig) -> tuple[float, float]:
    """alpha and beta: from config if given, else percentiles of the
    corpus's edge-weight distribution (as the source paper recommends)."""
    weights = [d["weight"] for _, _, d in graph.edges(data=True)]
    if not weights:
        return (config.alpha or 0.0, config.beta or 1.0)
    alpha = config.alpha if config.alpha is not None else float(np.percentile(weights, config.low_percentile))
    beta = config.beta if config.beta is not None else float(np.percentile(weights, config.high_percentile))
    if beta < alpha:
        alpha, beta = beta, alpha
    return alpha, beta


def apply_double_threshold(graph: nx.Graph, alpha: float, beta: float) -> dict:
    """Split edges into candidates (alpha <= M <= beta), too weak and too common."""
    split = {"candidates": [], "below_alpha": 0, "above_beta": 0}
    for u, v, data in graph.edges(data=True):
        w = data["weight"]
        if w < alpha - 1e-12:
            split["below_alpha"] += 1
        elif w > beta + 1e-12:
            split["above_beta"] += 1
        else:
            split["candidates"].append((u, v))
    return split


# ---------------------------------------------------------------------------
# E. Evidence-based ranking
# ---------------------------------------------------------------------------

def _evidence_hits(
    records_by_id: dict,
    paper_ids: set[str],
    field_name: str,
    names: tuple[str, str],
    papers_a: set[str],
    papers_b: set[str],
    semantic: Callable[[str], float] | None,
    semantic_threshold: float,
) -> list[dict]:
    """Evidence about THIS pair, not about either concept on its own.

    weight 1.0: the sentence mentions both concepts (or is semantically close
                to the pair when an embedding model is available);
    weight 0.5: the sentence mentions one concept (the rarer one, or the common one
                together with the other's setting) and its paper uses the other.
    A sentence that only mentions one concept, in a paper without the other,
    says nothing about the combination and is not counted."""
    a_name, b_name = names
    hits = []

    def in_context(name: str, sentence: str) -> bool:
        return any(vocab.mentions(t, sentence) for t in vocab.context_terms(name) - {name})

    for pid in sorted(paper_ids):
        fields = as_record_fields(records_by_id[pid].get("fields"))
        best = None
        for sentence in fields[field_name]:
            has_a, has_b = vocab.mentions(a_name, sentence), vocab.mentions(b_name, sentence)
            if has_a and has_b:
                weight, match = 1.0, "mentions both"
            elif (has_a and pid in papers_b and (len(papers_a) <= len(papers_b) or in_context(b_name, sentence))) or (
                has_b and pid in papers_a and (len(papers_b) <= len(papers_a) or in_context(a_name, sentence))
            ):
                # The named concept must be the rarer, more specific one, or the
                # sentence must also name the other's setting ("ViT ... on medical
                # images" for ChestX-ray14). A limitation about a widely used
                # concept alone (a ResNet batch-norm note) in a paper that also
                # touches the rare one is about the common concept, not the pair.
                weight, match = 0.5, "mentions one; paper uses the other"
            elif semantic is not None and (has_a or has_b) and (score := semantic(sentence)) >= semantic_threshold:
                # Names one concept and is close in meaning to the pair: a
                # paraphrase of the other. A sentence naming neither concept
                # ("a solid baseline for segmentation") is too generic to count.
                weight, match = 0.5, f"mentions one; semantic {score:.2f}"
            else:
                continue
            if best is None or weight > best["weight"]:
                best = {"paper_id": pid, "field": field_name, "text": sentence, "match": match, "weight": weight}
            if weight == 1.0:
                break
        if best:
            hits.append(best)
    return hits


def _trend_signal(paper_ids: set[str], years: dict[str, int]) -> float:
    """0..1: how recent the papers on these concepts are within the corpus."""
    known = [years[p] for p in paper_ids if p in years]
    if not known or not years:
        return 0.0
    lo, hi = min(years.values()), max(years.values())
    if hi == lo:
        return 0.5
    return float(np.mean([(y - lo) / (hi - lo) for y in known]))


def rank_candidates(
    graph: nx.Graph,
    candidates: list[tuple[str, str]],
    records: list[dict],
    alpha: float,
    beta: float,
    config: GapConfig,
    embed_fn: EmbedFn | None = None,
) -> list[dict]:
    records_by_id = {r["paper_id"]: r for r in records}
    years = {
        r["paper_id"]: as_record_fields(r.get("fields"))["year"]
        for r in records
        if as_record_fields(r.get("fields"))["year"]
    }
    w1, w2, w3, w4 = config.weights
    ranked = []
    for u, v in candidates:
        a, b = graph.nodes[u], graph.nodes[v]
        edge = graph.edges[u, v]
        weight = edge["weight"]
        support = a["papers"] | b["papers"]
        names = (a["name"], b["name"])

        semantic = None
        if embed_fn:
            target = np.asarray(embed_fn([f"{a['name']} {b['name']}"])[0], dtype=float)

            def semantic(sentence: str, target=target) -> float:
                vec = np.asarray(embed_fn([sentence])[0], dtype=float)
                denom = (np.linalg.norm(vec) * np.linalg.norm(target)) or 1.0
                return float(vec @ target / denom)

        lim = _evidence_hits(records_by_id, support, "limitations", names, a["papers"], b["papers"],
                             semantic, config.semantic_evidence_threshold)
        fut = _evidence_hits(records_by_id, support, "future_work", names, a["papers"], b["papers"],
                             semantic, config.semantic_evidence_threshold)

        # Novelty against chance: if A is in n_a papers and B in n_b of N, they
        # would appear together in about n_a*n_b/N papers by chance alone. A gap
        # is a pair seen together much LESS often than that.
        total_papers = graph.graph["total_papers"]
        observed = len(edge["papers"])
        expected = len(a["papers"]) * len(b["papers"]) / max(total_papers, 1)
        n_score = max(0.0, 1.0 - observed / expected) if expected > 0 else 0.0
        l_score = min(1.0, sum(h["weight"] for h in lim) / config.evidence_saturation)
        f_score = min(1.0, sum(h["weight"] for h in fut) / config.evidence_saturation)
        t_score = _trend_signal(support, years)
        total = w1 * n_score + w2 * l_score + w3 * f_score + w4 * t_score

        reasons = [
            f"Studied together in {observed} of {total_papers} papers (M = {weight:.2f}, inside the band "
            f"{alpha:.2f}-{beta:.2f}); {a['name']} appears in {len(a['papers'])} papers and {b['name']} in "
            f"{len(b['papers'])}, so about {expected:.1f} joint papers would be expected by chance."
        ]
        if lim:
            reasons.append(f"{len(lim)} paper(s) report limitations involving this combination.")
        if fut:
            reasons.append(f"{len(fut)} paper(s) suggest future work involving this combination.")
        if t_score >= 0.6:
            reasons.append("Papers on these concepts are concentrated in recent years.")

        gap = {
            "concept_a": {"name": a["name"], "type": a["type"], "papers": len(a["papers"])},
            "concept_b": {"name": b["name"], "type": b["type"], "papers": len(b["papers"])},
            "co_occurrence": round(weight, 4),
            "observed_papers": observed,
            "expected_papers": round(expected, 2),
            "papers_with_both": sorted(edge["papers"]),
            "scores": {
                "novelty_N": round(n_score, 3),
                "limitations_L": round(l_score, 3),
                "future_work_F": round(f_score, 3),
                "trend_T": round(t_score, 3),
                "total_S": round(total, 3),
            },
            "reasons": reasons,
            "evidence": lim + fut,
        }
        gap["statement"] = phrase_gap_statement(gap)
        ranked.append(gap)

    ranked.sort(key=lambda g: (-g["scores"]["total_S"], -g["expected_papers"], g["concept_a"]["name"]))
    return ranked


def group_shared_evidence(ranked: list[dict]) -> list[dict]:
    """Collapse candidates that are one finding seen several ways.

    "DeiT cannot be applied directly to dense prediction" supports DeiT +
    object detection, DeiT + MS COCO and DeiT + semantic segmentation. Listing
    it three times fills the top-k with one idea. Candidates that share a
    concept and have exactly the same evidence sentences are merged into the
    best-ranked one, with the others listed under "also_with"."""
    kept: list[dict] = []
    index: dict[tuple, dict] = {}
    for gap in ranked:
        texts = frozenset(e["text"] for e in gap["evidence"])
        if not texts:
            kept.append(gap)
            continue
        names = (gap["concept_a"]["name"], gap["concept_b"]["name"])
        leader = None
        for name in names:
            leader = index.get((name, texts))
            if leader:
                other = names[1] if name == names[0] else names[0]
                other_type = gap["concept_b"]["type"] if other == names[1] else gap["concept_a"]["type"]
                leader.setdefault("also_with", []).append({"name": other, "type": other_type, "paired_with": name,
                                                          "total_S": gap["scores"]["total_S"]})
                break
        if leader:
            continue
        kept.append(gap)
        for name in names:
            index.setdefault((name, texts), gap)
    for gap in kept:
        if gap.get("also_with"):
            others = ", ".join(o["name"] for o in gap["also_with"])
            gap["reasons"].append(f"The same evidence also supports pairing with: {others} (merged into this gap).")
            gap["statement"] = gap["statement"].rstrip(".") + f"; the same evidence also covers {others}."
    return kept


def phrase_gap_statement(gap: dict) -> str:
    """A one-sentence, template-based description. No LLM is used, so the
    statement can never claim more than the computed evidence."""
    a, b = gap["concept_a"], gap["concept_b"]
    n = len(gap["papers_with_both"])
    extra = []
    if gap["scores"]["limitations_L"] > 0:
        extra.append("reported limitations")
    if gap["scores"]["future_work_F"] > 0:
        extra.append("future-work suggestions")
    tail = f", supported by {' and '.join(extra)}" if extra else ""
    return (
        f"Potential research gap: {a['name']} ({a['type']}) with {b['name']} ({b['type']}) "
        f"is studied together in only {n} paper(s){tail}."
    )


def cached_embedder(embed_fn: EmbedFn) -> EmbedFn:
    """Wrap an embedding function so each distinct string is embedded once."""
    cache: dict[str, list[float]] = {}

    def embed(texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in cache]
        if missing:
            cache.update(zip(missing, embed_fn(missing)))
        return [cache[t] for t in texts]

    return embed


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def find_gaps(
    records: list[dict],
    config: GapConfig | None = None,
    embed_fn: EmbedFn | None = None,
) -> dict:
    """Run steps B-E over a set of paper records and return ranked gaps."""
    config = config or GapConfig()
    if embed_fn is not None:
        embed_fn = cached_embedder(embed_fn)
    if not records:
        return {"papers": 0, "candidates": [], "parameters": {}, "message": "No papers to analyse."}

    mapping, merges = normalise_concepts(records, embed_fn, config.similarity_threshold)
    graph = build_concept_graph(records, mapping, config)
    alpha, beta = compute_thresholds(graph, config)
    split = apply_double_threshold(graph, alpha, beta)
    supported = [
        (u, v) for u, v in split["candidates"]
        if len(graph.nodes[u]["papers"]) >= config.min_concept_papers
        and len(graph.nodes[v]["papers"]) >= config.min_concept_papers
    ]
    split["excluded_low_support"] = len(split["candidates"]) - len(supported)
    max_papers = config.max_concept_fraction * len(records)
    umbrella = sorted(
        {graph.nodes[n]["name"] for n in graph.nodes if len(graph.nodes[n]["papers"]) > max_papers}
    ) if len(records) >= config.min_papers_for_results else []
    specific = [
        (u, v) for u, v in supported
        if graph.nodes[u]["name"] not in umbrella and graph.nodes[v]["name"] not in umbrella
    ]
    split["excluded_umbrella"] = len(supported) - len(specific)

    def meaningful(u: str, v: str) -> bool:
        a, b = graph.nodes[u], graph.nodes[v]
        if a["name"] in vocab.COMPONENTS or b["name"] in vocab.COMPONENTS:
            return False
        kinds = {a["type"]: a["name"], b["type"]: b["name"]}
        if "dataset" in kinds and "task" in kinds and not vocab.dataset_supports(kinds["dataset"], kinds["task"]):
            return False  # e.g. CIFAR-100 has no segmentation labels: impossible, not a gap
        if "dataset" in kinds and "method" in kinds and not vocab.method_fits_dataset(kinds["method"], kinds["dataset"]):
            return False  # e.g. Faster R-CNN on CIFAR-10: a detector on a classification-only set
        if a["type"] == b["type"] == "method" and vocab.substitutes(a["name"], b["name"]):
            return False  # ResNet vs MobileNet: alternatives, not a combination
        return True

    meaningful_pairs = [(u, v) for u, v in specific if meaningful(u, v)]
    split["excluded_not_meaningful"] = len(specific) - len(meaningful_pairs)
    split["candidates"] = meaningful_pairs
    ranked = rank_candidates(graph, split["candidates"], records, alpha, beta, config, embed_fn)
    not_novel = [g for g in ranked if g["scores"]["novelty_N"] < config.min_novelty]
    ranked = [g for g in ranked if g["scores"]["novelty_N"] >= config.min_novelty]
    before_grouping = len(ranked)
    ranked = group_shared_evidence(ranked)

    warnings = []
    if len(records) < config.min_papers_for_results:
        warnings.append(
            f"Only {len(records)} papers. Gap discovery needs a corpus of related papers "
            f"(about {config.min_papers_for_results}+) before co-occurrence means anything; "
            "treat these candidates as a demonstration, not findings."
        )
    if abs(beta - alpha) < 1e-9:
        warnings.append(
            "alpha equals beta: almost every pair occurs in the same number of papers, so the "
            "thresholds cannot separate rare from common pairs. Add more papers."
        )

    return {
        "papers": len(records),
        "parameters": {
            "alpha": round(alpha, 4),
            "beta": round(beta, 4),
            "thresholds_from": "config" if config.alpha is not None and config.beta is not None else "corpus percentiles",
            "low_percentile": config.low_percentile,
            "high_percentile": config.high_percentile,
            "weights": dict(zip(("N", "L", "F", "T"), config.weights)),
            "semantic_matching": embed_fn is not None,
        },
        "graph": {
            "concepts": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
            "candidates": len(split["candidates"]),
            "excluded_below_alpha": split["below_alpha"],
            "excluded_above_beta": split["above_beta"],
            "excluded_low_support": split["excluded_low_support"],
            "min_concept_papers": config.min_concept_papers,
            "excluded_umbrella": split["excluded_umbrella"],
            "umbrella_concepts": umbrella,
            "excluded_not_meaningful": split["excluded_not_meaningful"],
            "excluded_not_novel": len(not_novel),
            "merged_shared_evidence": before_grouping - len(ranked),
            "ranked_candidates": len(ranked),
        },
        "warnings": warnings,
        "normalisation_merges": merges,
        "candidates": ranked[: config.top_k],
    }


# ---------------------------------------------------------------------------
# Baseline: the original Review-1 frequency method
# ---------------------------------------------------------------------------

def frequency_baseline(records: list[dict], threshold: int = 1) -> list[dict]:
    """Count every method x dataset combination (exact lower-case names, no
    semantic matching) and flag those appearing in <= threshold papers."""
    methods, datasets, counts = set(), set(), Counter()
    for rec in records:
        fields = as_record_fields(rec.get("fields"))
        ms = {m.strip().lower() for m in fields["methods"] if m.strip()}
        ds = {d.strip().lower() for d in fields["datasets"] if d.strip()}
        methods |= ms
        datasets |= ds
        for pair in itertools.product(ms, ds):
            counts[pair] += 1
    flagged = [
        {"method": m, "dataset": d, "paper_count": counts[(m, d)], "flag": "underexplored"}
        for m, d in itertools.product(sorted(methods), sorted(datasets))
        if counts[(m, d)] <= threshold
    ]
    flagged.sort(key=lambda g: (g["paper_count"], g["method"], g["dataset"]))
    return flagged
