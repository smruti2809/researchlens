"""Trend-analysis results for the report.

    python -m evaluation.save_trend_results

Needs BERTopic for the topic part (the method trends work without it):
    pip install bertopic==0.17.4 "umap-learn<0.6" "numpy<2"

Writes evaluation/results/trends_v1.json with
  methods  - methods per publication year; emerging / declining methods
             (share of the later half of the years vs the earlier half)
  topics   - BERTopic topics over the passages of all papers, each topic's
             share of the passages per year and its early-to-late change
  stability- the topics re-fitted with two other random seeds; adjusted Rand
             index against the main run (1 = identical, 0 = chance)

Caveat for the report: the corpus was chosen by the team, so the trends
describe this corpus, not the whole field.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from evaluation.export_labelling_sheet import load_records
from services import trend_analysis, vector_store

HERE = Path(__file__).resolve().parent


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=HERE, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", default=HERE.parent / "storage" / "structured_fields.json")
    parser.add_argument("--owner", help="owner_id, when several accounts uploaded papers")
    parser.add_argument("--out", default=HERE / "results" / "trends_v1.json")
    args = parser.parse_args()

    records = load_records(Path(args.records), args.owner)
    owner_id = records[0]["owner_id"]
    methods = trend_analysis.trend_summary(records)
    docs = trend_analysis.passage_docs(records, vector_store.owner_chunks(owner_id))
    topics = trend_analysis.topic_trends(records, docs=docs, stability_seeds=(7, 123))

    print(f"Papers: {len(records)}; years: {', '.join(methods['years'])}; "
          f"papers without a year: {methods['papers_without_year']}\n")
    print("Methods gaining share (later years vs earlier years)")
    for e in methods["emerging"][:8]:
        print(f"  {e['method']:<26} {e['share_change']:+.3f}   ({e['early_papers']} -> {e['late_papers']} papers)")
    print("Methods losing share")
    for e in methods["declining"][:8]:
        print(f"  {e['method']:<26} {e['share_change']:+.3f}   ({e['early_papers']} -> {e['late_papers']} papers)")

    print()
    if not topics.get("available"):
        print(f"Topics: not run. {topics.get('reason')}")
    else:
        print(f"Topics: {len(topics['topics'])} from {topics['documents']} passages of {topics['papers']} papers "
              f"({topics['outlier_passages']} passages in no topic); split year {topics['split_year']}")
        print(f"  passages per year: {topics['passages_per_year']}")
        for t in topics["topics"]:
            print(f"  [{t['topic']}] {', '.join(t['words'][:6])}")
            print(f"       {t['passages']} passages, {t['papers']} papers, change {t['share_change']:+.3f}")
        print("Stability (adjusted Rand index vs seed 42): "
              + ", ".join(f"seed {s['seed']} = {s['adjusted_rand_index']}" for s in topics["stability"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"commit": _commit(), "methods": methods, "topics": topics}, indent=2,
                              ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
