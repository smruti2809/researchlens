"""Make the files the team needs to label research gaps by hand.

    python -m evaluation.export_labelling_sheet

Reads the uploaded papers (storage/structured_fields.json) and writes, into
evaluation/labelling/:

  papers.csv          one row per paper: title, year, what it uses, and the
                      limitation / future-work sentences that were extracted.
                      A reading aid: labellers should still read each paper's
                      conclusion themselves.
  concept_names.csv   the names to use when writing a gap, so everyone spells
                      "MS COCO" the same way (aliases are also accepted).
  labels_<name>.csv   an empty sheet for each labeller (--labellers a b c).

Labellers must NOT look at /gaps output while labelling, or the evaluation
measures agreement with the tool instead of the tool's accuracy.

Open the CSVs in Excel. When done, merge the agreed rows into labels_final.csv
(same columns, agreed = yes) and run:

    python -m evaluation.evaluate_gaps --records storage/structured_fields.json --labels evaluation/labelling/labels_final.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from services import vocab  # noqa: E402
from services.structured_extraction import as_record_fields  # noqa: E402

LABEL_COLUMNS = ["concept_a", "concept_b", "labeller", "source_paper", "reason", "agreed"]


def load_records(path: Path, owner: str | None = None) -> list[dict]:
    """Accept both the paper store (dict keyed by paper_id) and the
    {"records": [...]} format. With several accounts in the store, pick one
    with --owner so the same paper is not counted twice."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "records" in data:
        return data["records"]
    records = [{"paper_id": pid, **rec} for pid, rec in data.items()]
    owners = Counter(r.get("owner_id") for r in records)
    if owner:
        records = [r for r in records if r.get("owner_id") == owner]
    elif len(owners) > 1:
        listing = ", ".join(f"{o} ({n} papers)" for o, n in owners.most_common())
        raise SystemExit(f"The store holds papers from several accounts: {listing}. Pick one with --owner <id>.")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", default=HERE.parent / "storage" / "structured_fields.json")
    parser.add_argument("--owner", help="owner_id to use when several accounts uploaded papers")
    parser.add_argument("--labellers", nargs="+", default=["member1", "member2", "member3"])
    parser.add_argument("--out", default=HERE / "labelling")
    args = parser.parse_args()

    records = load_records(Path(args.records), args.owner)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in records:
        f = as_record_fields(r.get("fields"))
        rows.append({
            "paper_id": r["paper_id"],
            "file": r.get("filename", ""),
            "title": f["title"],
            "year": f["year"] or "",
            "methods": "; ".join(f["methods"]),
            "datasets": "; ".join(f["datasets"]),
            "tasks": "; ".join(f["tasks"]),
            "limitations": " | ".join(f["limitations"]),
            "future_work": " | ".join(f["future_work"]),
        })
    rows.sort(key=lambda x: (str(x["year"]), x["title"]))
    # utf-8-sig so Excel shows ligatures and dashes correctly
    with (out / "papers.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["paper_id"])
        w.writeheader()
        w.writerows(rows)

    with (out / "concept_names.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["type", "name", "also_accepted"])
        for kind, table in (("method", vocab.METHODS), ("dataset", vocab.DATASETS), ("task", vocab.TASKS)):
            for name, aliases in sorted(table.items()):
                w.writerow([kind, name, "; ".join(a for a in aliases if a != name)])

    for person in args.labellers:
        path = out / f"labels_{person}.csv"
        if path.exists():
            print(f"kept existing {path.name}")
            continue
        with path.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(LABEL_COLUMNS)
            w.writerow(["Vision Transformer", "Edge deployment", person, "(file name)",
                        "EXAMPLE ROW - delete me. Paper says ViT is too heavy for edge devices.", ""])

    print(f"{len(rows)} papers -> {out / 'papers.csv'}")
    print(f"concept names -> {out / 'concept_names.csv'}")
    print(f"label sheets -> {', '.join('labels_' + p + '.csv' for p in args.labellers)}")


if __name__ == "__main__":
    main()
