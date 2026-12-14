"""
[Member 2] Evaluate gap discovery against the frequency baseline.

Runs four variants on the same records and reference labels:

    1. baseline        - Review-1 frequency counting (method x dataset)
    2. graph           - graph + double thresholds, no normalisation, no evidence
    3. graph+norm      - + semantic concept normalisation
    4. full            - + evidence-based ranking (the ResearchLens method)

and reports precision, recall, F1 and precision@k for each.

Usage (from backend/):
    python -m evaluation.evaluate_gaps
    python -m evaluation.evaluate_gaps --records my_records.json --labels my_labels.json --k 5
    python -m evaluation.evaluate_gaps --semantic   # use Sentence Transformers

Records file: {"records": [{"paper_id": ..., "fields": {...}}]}  (paper_store format)
Labels file:  {"gaps": [["concept A", "concept B"], ...]}       (manually labelled)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from services import gap_discovery as gd
from evaluation.export_labelling_sheet import load_records
from services import vocab

HERE = Path(__file__).resolve().parent


def _key(name: str) -> str:
    for field in ("methods", "datasets", "tasks"):
        canon = vocab.canonical(field, name)
        if canon:
            return canon.lower()
    return vocab.simple_key(name)


def pair(a: str, b: str) -> frozenset:
    return frozenset({_key(a), _key(b)})


def raw_pair(a: str, b: str) -> frozenset:
    """Exact lower-case strings: the baseline has no alias knowledge."""
    return frozenset({a.strip().lower(), b.strip().lower()})


def listed_pairs(candidates: list[dict]) -> list[frozenset]:
    """Every pair the output claims, in rank order. A grouped gap lists its
    merged partners under also_with; those are claims too, so they are scored
    (right after their group's leader) exactly as before grouping."""
    out = []
    for g in candidates:
        a, b = g["concept_a"]["name"], g["concept_b"]["name"]
        out.append(pair(a, b))
        for other in g.get("also_with", []):
            out.append(pair(other["paired_with"], other["name"]))
    return out


def scores(predicted: list[frozenset], gold: set[frozenset], k: int) -> dict:
    unique = list(dict.fromkeys(predicted))
    hits = [p for p in unique if p in gold]
    precision = len(hits) / len(unique) if unique else 0.0
    recall = len(set(hits)) / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    top = unique[:k]
    p_at_k = sum(1 for p in top if p in gold) / len(top) if top else 0.0
    return {"predicted": len(unique), "correct": len(set(hits)), "precision": round(precision, 3),
            "recall": round(recall, 3), "f1": round(f1, 3), f"precision@{k}": round(p_at_k, 3)}


def _no_alias_mapping(records):
    """Normalisation switched off: every raw string is its own concept."""
    mapping = {}
    for rec in records:
        for field in gd.CONCEPT_FIELDS:
            for term in rec["fields"].get(field, []):
                mapping[(field, term)] = term.strip()
    return mapping


def run(records: list[dict], gold_pairs: list[list[str]], k: int, embed_fn=None, min_novelty: float = 0.2) -> dict:
    gold = {pair(a, b) for a, b in gold_pairs}
    gold_raw = {raw_pair(a, b) for a, b in gold_pairs}
    results = {}

    # 1. Baseline: rank by lowest count first, as Review-1 did.
    flagged = gd.frequency_baseline(records, threshold=1)
    results["1_baseline"] = scores([raw_pair(g["method"], g["dataset"]) for g in flagged], gold_raw, k)

    config = gd.GapConfig(top_k=1000, min_novelty=min_novelty)

    # 2. Graph + thresholds without normalisation or evidence (rank by novelty only).
    mapping = _no_alias_mapping(records)
    graph = gd.build_concept_graph(records, mapping, config)
    alpha, beta = gd.compute_thresholds(graph, config)
    cands = gd.apply_double_threshold(graph, alpha, beta)["candidates"]
    cands.sort(key=lambda e: graph.edges[e]["weight"])
    results["2_graph"] = scores(
        [raw_pair(graph.nodes[u]["name"], graph.nodes[v]["name"]) for u, v in cands], gold_raw, k
    )

    # 3. + normalisation (novelty-only ranking).
    no_evidence = gd.GapConfig(top_k=1000, weights=(1.0, 0.0, 0.0, 0.0), min_novelty=min_novelty)
    out = gd.find_gaps(records, no_evidence, embed_fn)
    results["3_graph+norm"] = scores(listed_pairs(out["candidates"]), gold, k)

    # 4. Full method.
    out = gd.find_gaps(records, config, embed_fn)
    results["4_full"] = scores(listed_pairs(out["candidates"]), gold, k)
    results["_parameters"] = out["parameters"]
    return results


def load_labels(path: Path) -> list[list[str]]:
    """JSON {"gaps": [[a, b], ...]} or a labelling CSV. In a CSV only rows
    marked agreed = yes count when that column is filled in anywhere."""
    if path.suffix.lower() != ".csv":
        return json.loads(path.read_text(encoding="utf-8"))["gaps"]
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("concept_a") or "").strip() and (r.get("concept_b") or "").strip()]
    rows = [r for r in rows if not (r.get("reason") or "").startswith("EXAMPLE ROW")]
    if any((r.get("agreed") or "").strip() for r in rows):
        rows = [r for r in rows if (r.get("agreed") or "").strip().lower() in {"yes", "y", "true", "1"}]
    return [[r["concept_a"].strip(), r["concept_b"].strip()] for r in rows]


def print_agreement(paths: list[str]) -> None:
    """Pairwise overlap between labellers (Jaccard). Low agreement means the
    gap definition needs discussing before the labels are merged."""
    sets = {Path(p).stem: {pair(a, b) for a, b in load_labels(Path(p))} for p in paths}
    names = list(sets)
    empty = [n for n in names if not sets[n]]
    if empty:
        print(f"Not labelled yet: {', '.join(empty)}. Open each labels_<name>.csv in Excel, delete the "
              "example row, add one row per gap, save as CSV, then run this again.")
        return
    for name in names:
        print(f"{name}: {len(sets[name])} gaps")
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            both, either = sets[x] & sets[y], sets[x] | sets[y]
            j = len(both) / len(either) if either else 0.0
            print(f"{x} vs {y}: {len(both)} in common, Jaccard = {j:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", default=HERE / "sample_records.json")
    parser.add_argument("--labels", default=HERE / "sample_labels.json")
    parser.add_argument("--owner", help="owner_id, when several accounts uploaded papers")
    parser.add_argument("--agreement", nargs="+", metavar="LABELS_CSV",
                        help="Only report how far labellers agree (two or more labels_<name>.csv).")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--semantic", action="store_true", help="Use Sentence Transformers embeddings.")
    parser.add_argument("--min-novelty", type=float, default=0.2,
                        help="Novelty filter (default 0.2). Tiny or synthetic corpora may need 0.")
    args = parser.parse_args()

    if args.agreement:
        print_agreement(args.agreement)
        return
    if not Path(args.labels).exists():
        raise SystemExit(f"{args.labels} does not exist yet. Make it after the labelling meeting: copy the "
                         "rows from every labels_<name>.csv into it and write yes in 'agreed' for the gaps "
                         "the team accepts.")
    records = load_records(Path(args.records), args.owner)
    labels = load_labels(Path(args.labels))
    if not labels:
        raise SystemExit(f"{args.labels} has no agreed gaps yet (write yes in the 'agreed' column).")
    embed_fn = None
    if args.semantic:
        from services.embeddings import embed_texts

        embed_fn = embed_texts

    results = run(records, labels, args.k, embed_fn, args.min_novelty)
    params = results.pop("_parameters")
    print(f"Papers: {len(records)}   Reference gaps: {len(labels)}   "
          f"alpha={params['alpha']} beta={params['beta']}   semantic={params['semantic_matching']}\n")
    header = f"{'variant':<15}{'predicted':>10}{'correct':>9}{'precision':>11}{'recall':>8}{'F1':>7}{'P@' + str(args.k):>7}"
    print(header)
    print("-" * len(header))
    for name, s in results.items():
        print(f"{name:<15}{s['predicted']:>10}{s['correct']:>9}{s['precision']:>11}{s['recall']:>8}{s['f1']:>7}{s[f'precision@{args.k}']:>7}")
    if any(s["predicted"] == 0 for s in results.values()):
        print("\nNote: a variant predicted no gaps. On a small corpus no pair is rarer than chance, so the "
              "novelty filter removes everything. Use a real corpus (20+ papers), or --min-novelty 0 to "
              "see the ranking without the filter.")


if __name__ == "__main__":
    main()
