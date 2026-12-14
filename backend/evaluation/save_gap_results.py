"""Save the gap-discovery results for the report, without the browser.

    python -m evaluation.save_gap_results

Runs exactly what GET /gaps runs (same defaults: percentiles 25/75, top_k 20)
on the uploaded papers, and writes into evaluation/results/:

  gaps_v1_exact.json      semantic = false (exact-term evidence)
  gaps_v1_semantic.json   semantic = true  (embedding evidence)
  gaps_baseline.json      the Review-1 frequency baseline

Each file records the git commit it was produced with.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from evaluation.export_labelling_sheet import load_records
from services import gap_discovery as gd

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
    parser.add_argument("--out", default=HERE / "results")
    parser.add_argument("--skip-semantic", action="store_true", help="Do not load the embedding model.")
    args = parser.parse_args()

    records = load_records(Path(args.records), args.owner)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"commit": _commit(), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "papers": len(records)}
    config = gd.GapConfig(low_percentile=25, high_percentile=75, top_k=20)  # GET /gaps defaults

    runs = {"gaps_v1_exact.json": None}
    if not args.skip_semantic:
        from services.embeddings import embed_texts

        runs["gaps_v1_semantic.json"] = embed_texts
    for name, embed in runs.items():
        result = gd.find_gaps(records, config, embed)
        (out / name).write_text(json.dumps({"run": meta, **result}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: {len(result['candidates'])} candidates")

    baseline = {"run": meta, "method": "frequency baseline (Review-1)", "threshold": 1,
                "flagged": gd.frequency_baseline(records, 1)}
    (out / "gaps_baseline.json").write_text(json.dumps(baseline, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"gaps_baseline.json: {len(baseline['flagged'])} flagged")
    print(f"saved in {out}")


if __name__ == "__main__":
    main()
