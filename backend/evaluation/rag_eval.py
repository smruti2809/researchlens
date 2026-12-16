"""RAG question-answering evaluation on the uploaded corpus.

    python -m evaluation.rag_eval                 # top_k = 5, as /query
    python -m evaluation.rag_eval --show          # list every miss
    python -m evaluation.rag_eval --questions evaluation/qa_dev.json --sweep --out evaluation/results/rag_dev.json
                                                  # practice set: tune the relevance cut-off

Runs each question in evaluation/qa_questions.json through the same path as
POST /query (vector_store.search_multi, then generation.generate_answer) and
measures:

  Retrieval   Hit@1, Hit@5: a chunk of the right paper in the top 1 / 5.
              MRR: mean of 1 / rank of the first chunk of the right paper.
              Passage Hit@5: a top-5 chunk of the right paper contains the answer.
  Answers     Correct: the answer text contains the answer terms.
              Cites right paper: a citation points to a chunk of the right paper.
              Grounded: the system marked the answer as verified by citations.
  Refusal     For questions the corpus cannot answer: how often the system
              says so (the NO_ANSWER message or an unverified-answer warning).

Validity check first: a question counts only if its answer terms occur in the
stored text of its paper. Otherwise it is listed as invalid and left out, so a
wrong question cannot count against the system.

Without LLM_API_KEY the answers are extractive (the best-matching source
sentences, cited). With a key they come from the LLM; the report says which.
Writes evaluation/results/rag_eval.json.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

from evaluation.export_labelling_sheet import load_records
from services import generation, prompts, settings, vector_store

HERE = Path(__file__).resolve().parent
ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5})")


def key(text: str) -> str:
    """Lower-case letters, digits, '.', '%' only: survives PDF line breaks,
    hyphenation and spacing ("Region Pro- posal Network" -> "regionproposalnetwork")."""
    text = unicodedata.normalize("NFKC", text or "").lower().replace("×", "x")
    return re.sub(r"[^a-z0-9.%]", "", text)


def has_terms(text: str, terms: list[str]) -> bool:
    k = key(text)
    return all(any(key(alt) in k for alt in term.split("|")) for term in terms)


def paper_map(records: list[dict]) -> dict[str, str]:
    """arXiv id -> paper_id, from the uploaded file names."""
    out = {}
    for r in records:
        m = ARXIV_ID.search(r.get("filename", ""))
        if m:
            out[m.group(1)] = r["paper_id"]
    return out


def paper_text(paper_id: str, owner_id: str) -> str:
    got = vector_store._get_collection().get(
        where={"$and": [{"owner_id": owner_id}, {"paper_id": paper_id}]}, include=["documents"])
    return " ".join(got.get("documents") or [])


def run(questions: dict, records: list[dict], owner_id: str, top_k: int, max_distance: float | None = None) -> dict:
    ids = paper_map(records)
    all_papers = [r["paper_id"] for r in records]
    rows, invalid = [], []
    for q in questions["answerable"]:
        pid = ids.get(q["paper"])
        if not pid:
            invalid.append({**q, "why": "paper not uploaded"})
            continue
        if not has_terms(paper_text(pid, owner_id), q["answer_terms"]):
            invalid.append({**q, "why": "answer terms not found in the stored text"})
            continue
        hits = vector_store.search_multi(q["question"], all_papers, owner_id=owner_id, top_k=top_k)
        ranks = [i + 1 for i, h in enumerate(hits) if h["metadata"].get("paper_id") == pid]
        rank = ranks[0] if ranks else None
        passage = any(h["metadata"].get("paper_id") == pid and has_terms(h["text"], q["answer_terms"]) for h in hits)
        result = generation.generate_answer(q["question"], hits, max_distance=max_distance)
        cited = {s["paper_id"] for s in result["sources"] if s["ref"] in result["citations"]}
        rows.append({
            "id": q["id"], "question": q["question"], "paper": q["paper"], "rank": rank,
            "passage_hit": passage, "correct": has_terms(result["answer"], q["answer_terms"]),
            "cites_right_paper": pid in cited, "grounded": result["grounded"], "mode": result["mode"],
            "top_distance": round(hits[0]["distance"], 4) if hits else None,
            "answer": result["answer"][:400],
        })

    refusals = []
    for q in questions["unanswerable"]:
        hits = vector_store.search_multi(q["question"], all_papers, owner_id=owner_id, top_k=top_k)
        result = generation.generate_answer(q["question"], hits, max_distance=max_distance)
        refused = result["answer"].strip() == prompts.NO_ANSWER or not result["grounded"]
        refusals.append({"id": q["id"], "question": q["question"], "refused": refused,
                         "top_distance": round(hits[0]["distance"], 4) if hits else None,
                         "answer": result["answer"][:300]})

    n = len(rows) or 1
    summary = {
        "valid_questions": len(rows), "invalid_questions": len(invalid), "top_k": top_k,
        "answer_mode": rows[0]["mode"] if rows else ("llm" if settings.llm_api_key() else "extractive"),
        "hit@1": round(sum(r["rank"] == 1 for r in rows) / n, 3),
        f"hit@{top_k}": round(sum(r["rank"] is not None for r in rows) / n, 3),
        "mrr": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3),
        f"passage_hit@{top_k}": round(sum(r["passage_hit"] for r in rows) / n, 3),
        "answer_correct": round(sum(r["correct"] for r in rows) / n, 3),
        "cites_right_paper": round(sum(r["cites_right_paper"] for r in rows) / n, 3),
        "grounded": round(sum(r["grounded"] for r in rows) / n, 3),
        "unanswerable": len(refusals),
        "refusal_rate": round(sum(r["refused"] for r in refusals) / (len(refusals) or 1), 3),
    }
    return {"summary": summary, "answerable": rows, "unanswerable": refusals, "invalid": invalid}


def sweep(report: dict) -> list[dict]:
    """What a relevance cut-off would do, from one run without it: an
    out-of-corpus question is refused when its best distance is above the
    cut-off; an answerable one is wrongly refused the same way."""
    ans, una = report["answerable"], report["unanswerable"]
    dists = sorted({r["top_distance"] for r in ans + una if r["top_distance"] is not None})
    if not dists:
        return []
    lo, hi = dists[0], dists[-1]
    steps = [round(lo + (hi - lo) * i / 12, 3) for i in range(13)]
    rows = []
    for t in steps:
        kept = [r for r in ans if r["top_distance"] is not None and r["top_distance"] <= t]
        rows.append({
            "cutoff": t,
            "refuses_out_of_corpus": round(sum(r["top_distance"] > t for r in una) / (len(una) or 1), 3),
            "wrongly_refuses_answerable": round(1 - len(kept) / (len(ans) or 1), 3),
            "answer_correct": round(sum(r["correct"] for r in kept) / (len(ans) or 1), 3),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", default=HERE / "qa_questions.json")
    parser.add_argument("--records", default=HERE.parent / "storage" / "structured_fields.json")
    parser.add_argument("--owner", help="owner_id, when several accounts uploaded papers")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--show", action="store_true", help="List misses and invalid questions.")
    parser.add_argument("--max-distance", type=float, help="Relevance cut-off (default: the app's setting).")
    parser.add_argument("--sweep", action="store_true",
                        help="Run with no cut-off and print what each cut-off would do (use on the dev set only).")
    parser.add_argument("--out", default=HERE / "results" / "rag_eval.json")
    args = parser.parse_args()

    records = load_records(Path(args.records), args.owner)
    if not records:
        raise SystemExit("No uploaded papers found.")
    owner_id = records[0]["owner_id"]
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    cutoff = float("inf") if args.sweep else args.max_distance
    report = run(questions, records, owner_id, args.top_k, cutoff)
    if args.sweep:
        report["sweep"] = sweep(report)
    s, k = report["summary"], args.top_k

    print(f"Questions: {s['valid_questions']} valid, {s['invalid_questions']} invalid (left out); "
          f"{s['unanswerable']} unanswerable.  Answers: {s['answer_mode']}.\n")
    print("Retrieval")
    print(f"  Hit@1 {s['hit@1']:.0%}   Hit@{k} {s[f'hit@{k}']:.0%}   MRR {s['mrr']:.2f}   "
          f"answer passage in top {k}: {s[f'passage_hit@{k}']:.0%}")
    print("Answers")
    print(f"  contain the answer {s['answer_correct']:.0%}   cite the right paper {s['cites_right_paper']:.0%}   "
          f"grounded {s['grounded']:.0%}")
    print("Out-of-corpus questions")
    print(f"  refused or flagged as unverified {s['refusal_rate']:.0%} ({s['unanswerable']} questions)")

    if args.show:
        for r in report["answerable"]:
            if r["rank"] != 1 or not r["correct"]:
                print(f"\n  [{r['id']}] {r['question']}\n    rank of right paper: {r['rank']}  correct: {r['correct']}"
                      f"\n    answer: {r['answer'][:200]}")
        for r in report["unanswerable"]:
            if not r["refused"]:
                print(f"\n  [{r['id']}] (out of corpus) {r['question']}\n    answer: {r['answer'][:200]}")
    if args.sweep:
        print("\nRelevance cut-off sweep (cosine distance of the best passage)")
        print("  cut-off  refuses out-of-corpus  wrongly refuses answerable  answers correct")
        for row in report["sweep"]:
            print(f"  {row['cutoff']:<8} {row['refuses_out_of_corpus']:>12.0%} {row['wrongly_refuses_answerable']:>22.0%}"
                  f" {row['answer_correct']:>20.0%}")
    for q in report["invalid"]:
        print(f"  invalid [{q['id']}] {q['paper']}: {q['why']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
