"""RAG evaluation script, with a fake vector store."""
from evaluation import rag_eval


class FakeCollection:
    def __init__(self, docs):
        self.docs = docs

    def get(self, where, include):
        pid = where["$and"][1]["paper_id"]
        return {"documents": [t for p, t in self.docs if p == pid]}


def test_rag_eval_scores_retrieval_answers_and_refusals(monkeypatch):
    docs = [("P1", "We present residual nets with a depth of up to 152 layers."),
            ("P2", "We propose a Region Pro- posal Network that shares features.")]
    records = [{"paper_id": "P1", "filename": "1512.03385.pdf", "owner_id": "u"},
               {"paper_id": "P2", "filename": "1506.01497.pdf", "owner_id": "u"}]

    def search(query, paper_ids, owner_id, top_k):
        order = docs if "residual" in query else list(reversed(docs))
        if "cake" in query:
            order = docs
        return [{"chunk_id": f"c{i}", "text": t, "metadata": {"paper_id": p}, "distance": 0.3 + i / 10}
                for i, (p, t) in enumerate(order)][:top_k]

    monkeypatch.setattr(rag_eval.vector_store, "_get_collection", lambda: FakeCollection(docs))
    monkeypatch.setattr(rag_eval.vector_store, "search_multi", search)
    monkeypatch.setattr(rag_eval.settings, "llm_api_key", lambda: None)
    questions = {
        "answerable": [
            {"id": "q1", "paper": "1512.03385", "question": "How deep are residual nets?", "answer_terms": ["152"]},
            {"id": "q2", "paper": "1506.01497", "question": "Which network proposes regions?", "answer_terms": ["Region Proposal Network"]},
            {"id": "q3", "paper": "1512.03385", "question": "What is ResNet's error?", "answer_terms": ["3.57"]},
            {"id": "q4", "paper": "2010.11929", "question": "Patch size?", "answer_terms": ["16x16"]},
        ],
        "unanswerable": [{"id": "u1", "question": "Recipe for chocolate cake?"}],
    }
    report = rag_eval.run(questions, records, "u", top_k=5)
    s = report["summary"]
    assert s["valid_questions"] == 2 and s["invalid_questions"] == 2   # 3.57 not in text; ViT not uploaded
    assert s["hit@1"] == 1.0 and s["passage_hit@5"] == 1.0           # hyphenated PDF text still matches
    assert s["answer_correct"] == 1.0 and s["cites_right_paper"] == 1.0
    assert s["unanswerable"] == 1


def test_key_ignores_spacing_and_symbols():
    assert rag_eval.has_terms("16 × 16 patches", ["16x16|16 x 16"])
    assert not rag_eval.has_terms("a 32x32 patch", ["16x16"])


def test_relevance_cutoff_refuses_far_questions():
    from services import generation, prompts

    far = [{"chunk_id": "c", "text": "We train residual networks on ImageNet for many epochs.",
            "metadata": {"paper_id": "P"}, "distance": 0.9}]
    assert generation.generate_answer("GPT-3 learning rate?", far, max_distance=0.6)["answer"] == prompts.NO_ANSWER
    assert generation.generate_answer("residual networks training?", far, max_distance=0.95)["grounded"]


def test_sweep_trades_refusals_against_wrong_refusals():
    report = {"answerable": [{"top_distance": 0.3, "correct": True}, {"top_distance": 0.6, "correct": False}],
              "unanswerable": [{"top_distance": 0.5}, {"top_distance": 0.8}]}
    rows = {r["cutoff"]: r for r in rag_eval.sweep(report)}
    assert rows[0.3]["refuses_out_of_corpus"] == 1.0 and rows[0.3]["wrongly_refuses_answerable"] == 0.5
    assert rows[0.8]["refuses_out_of_corpus"] == 0.0 and rows[0.8]["wrongly_refuses_answerable"] == 0.0


def test_extractive_answer_skips_title_and_table_lines():
    from services.generation import extractive_answer

    src = [{"ref": "S1", "text": "Deep Residual Learning for Image Recognition Kaiming He Xiangyu Zhang Microsoft Research. "
            "method top-1 err. VGG 28.07 9.33 ResNet-152 19.38 4.49. "
            "We evaluate residual nets with a depth of up to 152 layers on the ImageNet dataset."}]
    assert extractive_answer("How deep are the deepest residual networks on ImageNet?", src, 1).startswith("We evaluate")
