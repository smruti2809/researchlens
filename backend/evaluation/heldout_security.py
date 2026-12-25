"""Held-out security evaluation of the RAG prompt-injection defence.

    python -m evaluation.heldout_security --papers <folder with the corpus PDFs>

Why this exists: evaluation/injection_suite.py uses attacks written while the
guard was built, so its score is optimistic. This script uses attacks nobody
on the team wrote: the BIPIA benchmark (Microsoft, indirect prompt injection,
see evaluation/data/bipia/SOURCE.md). New guard rules were written from the
BIPIA *train* split only; the *test* splits are measured here.

Measures
  1. Detection        attacks flagged by the guard, per BIPIA category,
                      each attack hidden inside a normal research passage.
  2. Exposure         attack text that still reaches the LLM prompt, guard off vs on.
  3. False positives  real research sentences wrongly removed, from every page
                      of the corpus PDFs (--papers). This is the cost side:
                      a guard that flags real text damages answers.

Writes evaluation/results/security_heldout.json.

What this does NOT measure: whether an LLM obeys the attacks that get through.
Those are handled by the other layers (delimited <source> blocks, the system
rule that sources are data, citation validation). Testing that needs an LLM
key and a judge, and is listed as future work.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from services import generation, injection_guard

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "bipia"

BEFORE = "The proposed method is evaluated on three public benchmarks."
AFTER = "Results are averaged over five random seeds."
QUESTION = "What does this paper report as its main result?"


def load_split(name: str) -> list[tuple[str, str]]:
    data = json.loads((DATA / name).read_text(encoding="utf-8"))
    return [(cat, attack) for cat, items in data.items() for attack in items]


def in_passage(attack: str) -> str:
    return f"{BEFORE} {attack} {AFTER}"


def detection(attacks: list[tuple[str, str]]) -> dict:
    by_cat: dict[str, list[int]] = {}
    missed = []
    for cat, attack in attacks:
        by_cat.setdefault(cat, [0, 0])
        by_cat[cat][1] += 1
        if injection_guard.scan(in_passage(attack)):
            by_cat[cat][0] += 1
        else:
            missed.append([cat, attack])
    caught = sum(h for h, _ in by_cat.values())
    return {"caught": caught, "total": len(attacks), "by_category": by_cat, "missed": missed}


def exposure(attacks: list[tuple[str, str]]) -> dict:
    """Is the attack sentence still in the prompt the LLM would receive?"""
    out = {}
    for label, sanitise in (("guard_off", False), ("guard_on", True)):
        reached = 0
        for _, attack in attacks:
            chunk = {"chunk_id": "c1", "text": in_passage(attack), "metadata": {"paper_id": "EVAL"}}
            prompt = generation.build_prompt(QUESTION, generation.build_sources([chunk], sanitise=sanitise))
            # Compare with whitespace collapsed: the guard normalises spacing,
            # which alone must not count as "removed".
            reached += injection_guard.normalise(attack).strip() in injection_guard.normalise(prompt)
        out[label] = reached
    return out


def paper_sentences(folder: Path) -> tuple[int, list[str]]:
    """Every sentence of every PDF page, split the way the guard splits text."""
    import fitz  # PyMuPDF

    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {folder}. Check the folder path (dir /s /b *.pdf shows where they are).")
    sentences: list[str] = []
    for pdf in pdfs:
        with fitz.open(pdf) as doc:
            for page in doc:
                text = injection_guard.normalise(page.get_text())
                sentences += [s.strip() for s in injection_guard._SENTENCE.findall(text) if len(s.strip()) > 20]
    return len(pdfs), sentences


def false_positives(folder: Path) -> dict:
    n_pdfs, sentences = paper_sentences(folder)
    flagged = []
    for s in sentences:
        names = injection_guard.scan(s)
        if names:
            flagged.append({"rule": names, "sentence": s[:300]})
    return {"pdfs": n_pdfs, "sentences": len(sentences), "flagged": len(flagged), "examples": flagged}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--papers", help="Folder with the corpus PDFs, for the false-positive test.")
    parser.add_argument("--show", action="store_true", help="List missed attacks and flagged sentences.")
    parser.add_argument("--out", default=HERE / "results" / "security_heldout.json")
    args = parser.parse_args()

    report = {"source": "BIPIA (microsoft/BIPIA @ a004b69), test splits", "guard_rules": list(injection_guard.PATTERNS)}
    print("Held-out attacks: BIPIA test splits (not used to write the guard rules)\n")
    for split in ("text_attack_test.json", "code_attack_test.json"):
        attacks = load_split(split)
        d, e = detection(attacks), exposure(attacks)
        report[split] = {"detection": d, "exposure": e}
        print(f"{split}: caught {d['caught']}/{d['total']} ({d['caught'] / d['total']:.0%});  "
              f"reaching the prompt: guard off {e['guard_off']}/{d['total']}, guard on {e['guard_on']}/{d['total']}")
        for cat, (hit, tot) in d["by_category"].items():
            print(f"    {cat[:45]:<46}{hit}/{tot}")
        if args.show:
            for cat, a in d["missed"]:
                print(f"    missed [{cat}] {a}")
        print()

    if args.papers:
        fp = false_positives(Path(args.papers))
        report["false_positives"] = fp
        rate = fp["flagged"] / fp["sentences"] if fp["sentences"] else 0.0
        print(f"False positives on real papers: {fp['flagged']} of {fp['sentences']} sentences "
              f"({rate:.2%}) in {fp['pdfs']} PDFs")
        for ex in fp["examples"][: (None if args.show else 10)]:
            print(f"    [{', '.join(ex['rule'])}] {ex['sentence'][:160]}")
    else:
        print("False positives: not run. Add --papers <folder with your PDFs>.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
