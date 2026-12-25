"""[Member 2] Gap-discovery algorithm."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from services import gap_discovery as gd

SAMPLE = json.loads((Path(__file__).resolve().parent.parent / "evaluation" / "sample_records.json").read_text())["records"]


def rec(pid, methods=(), datasets=(), tasks=(), limitations=(), future=(), year=None):
    return {"paper_id": pid, "fields": {
        "methods": list(methods), "datasets": list(datasets), "tasks": list(tasks),
        "limitations": list(limitations), "future_work": list(future), "year": year,
    }}


def toy_embedder(texts):
    """Deterministic fake embeddings: strings sharing letters point the
    same way. Good enough to test the merge rules."""
    vecs = []
    for t in texts:
        v = np.zeros(64)
        for ch in t.lower():
            v[ord(ch) % 64] += 1
        vecs.append((v / (np.linalg.norm(v) or 1)).tolist())
    return vecs


# --- B. Normalisation -------------------------------------------------------------

def test_aliases_merge_cnn_variants_but_not_vit():
    records = [rec("1", ["CNN"]), rec("2", ["Convolutional Neural Network"]), rec("3", ["convolutional network"]), rec("4", ["Vision Transformer"])]
    mapping, merges = gd.normalise_concepts(records)
    assert mapping[("methods", "Convolutional Neural Network")] == "CNN"
    assert mapping[("methods", "convolutional network")] == "CNN"
    assert mapping[("methods", "Vision Transformer")] == "Vision Transformer"
    assert any(m["from"] == "Convolutional Neural Network" for m in merges)


def test_version_numbers_never_merge_even_if_embeddings_agree():
    records = [rec("1", datasets=["CIFAR-10"]), rec("2", datasets=["CIFAR-100"])]
    mapping, _ = gd.normalise_concepts(records, embed_fn=toy_embedder, similarity_threshold=0.5)
    assert mapping[("datasets", "CIFAR-10")] != mapping[("datasets", "CIFAR-100")]


def test_known_different_concepts_never_merge():
    assert gd.validate_merge("methods", "CNN", "ViT") is False
    assert gd.validate_merge("methods", "ResNet-50", "ResNet-101") is False
    assert gd.validate_merge("methods", "my lightweight cnn", "my light-weight cnn") is True


def test_embedding_merges_unknown_spellings():
    records = [rec("1", ["Graph Attention Net"]), rec("2", ["graph attention nets"]), rec("3", ["Graph attention network"])]
    mapping, merges = gd.normalise_concepts(records, embed_fn=toy_embedder, similarity_threshold=0.9)
    assert len({mapping[("methods", t)] for t in ["Graph Attention Net", "graph attention nets", "Graph attention network"]}) == 1


# --- C. Graph -------------------------------------------------------------------

def test_graph_weights_are_document_fractions():
    records = [rec("1", ["CNN"], ["CIFAR-10"]), rec("2", ["CNN"], ["CIFAR-10"]), rec("3", ["CNN"], ["ImageNet"]), rec("4", ["SVM"], ["MNIST"])]
    mapping, _ = gd.normalise_concepts(records)
    graph = gd.build_concept_graph(records, mapping)
    assert graph.edges["method:CNN", "dataset:CIFAR-10"]["weight"] == pytest.approx(0.5)
    assert graph.edges["method:CNN", "dataset:ImageNet"]["weight"] == pytest.approx(0.25)
    assert graph.nodes["method:CNN"]["papers"] == {"1", "2", "3"}


# --- D. Thresholds -----------------------------------------------------------------

def test_double_threshold_band():
    records = [rec(str(i), ["CNN"], ["CIFAR-10"]) for i in range(8)] + [
        rec("8", ["CNN", "LSTM"], ["ImageNet"]), rec("9", ["SVM"], ["MNIST"]),
    ]
    mapping, _ = gd.normalise_concepts(records)
    graph = gd.build_concept_graph(records, mapping)
    split = gd.apply_double_threshold(graph, alpha=0.1, beta=0.5)
    pairs = {frozenset(p) for p in split["candidates"]}
    assert frozenset({"method:CNN", "dataset:ImageNet"}) in pairs       # 0.1: inside
    assert frozenset({"method:CNN", "dataset:CIFAR-10"}) not in pairs   # 0.9: too common
    assert split["above_beta"] == 1


def test_thresholds_from_corpus_percentiles():
    result = gd.find_gaps(SAMPLE)
    p = result["parameters"]
    assert p["thresholds_from"] == "corpus percentiles"
    assert 0 < p["alpha"] <= p["beta"] < 1


# --- E. Ranking ----------------------------------------------------------------------

def test_evidence_raises_rank():
    base = [rec(str(i), ["CNN"], ["CIFAR-10"]) for i in range(6)]
    records = base + [
        rec("a", ["Vision Transformer"], ["ChestX-ray14"], limitations=["Vision Transformer training is costly."], year=2024),
        rec("b", ["LSTM"], ["IMDB"], year=2018),
    ]
    result = gd.find_gaps(records, gd.GapConfig(alpha=0.05, beta=0.5, min_concept_papers=1, min_novelty=0))
    top = result["candidates"][0]
    assert {top["concept_a"]["name"], top["concept_b"]["name"]} == {"Vision Transformer", "ChestX-ray14"}
    assert top["scores"]["limitations_L"] > 0
    assert top["evidence"][0]["paper_id"] == "a"


def test_scores_are_bounded_and_statement_is_template():
    result = gd.find_gaps(SAMPLE, gd.GapConfig(min_novelty=0))
    assert result["candidates"]
    for gap in result["candidates"]:
        for value in gap["scores"].values():
            assert 0.0 <= value <= 1.0
        assert gap["statement"].startswith("Potential research gap:")


def test_empty_corpus():
    assert gd.find_gaps([])["candidates"] == []


# --- Baseline -----------------------------------------------------------------------

def test_frequency_baseline_counts_exact_strings():
    records = [rec("1", ["CNN"], ["CIFAR-10"]), rec("2", ["convolutional neural network"], ["CIFAR-10"])]
    flagged = gd.frequency_baseline(records, threshold=1)
    # The baseline cannot tell these are the same method - the weakness we fix.
    assert {g["method"] for g in flagged} == {"cnn", "convolutional neural network"}


def test_concept_and_its_family_is_not_a_gap():
    records = [
        rec("1", ["Vision Transformer", "Transformer", "Attention mechanism", "ResNet"], ["CIFAR-10"]),
        rec("2", ["BERT", "Transformer"], ["GLUE"]),
        rec("3", ["ResNet", "CNN"], ["ImageNet"]),
    ]
    mapping, _ = gd.normalise_concepts(records)
    graph = gd.build_concept_graph(records, mapping)
    assert not graph.has_edge("method:Transformer", "method:Vision Transformer")
    assert not graph.has_edge("method:Attention mechanism", "method:Vision Transformer")
    assert not graph.has_edge("method:BERT", "method:Transformer")
    assert not graph.has_edge("method:CNN", "method:ResNet")
    assert graph.has_edge("method:ResNet", "method:Vision Transformer")   # different families: kept


def test_single_paper_pairs_are_not_gaps_and_small_corpus_warns():
    # Each concept only exists in one paper: those pairs describe the paper, not a gap.
    records = [rec("1", ["RAG", "BM25"], ["MS MARCO"]), rec("2", ["BERT"], ["GLUE"]),
               rec("3", ["ResNet"], ["ImageNet"]), rec("4", ["LSTM"], ["IMDB"])]
    result = gd.find_gaps(records)
    assert result["candidates"] == []
    assert result["graph"]["excluded_low_support"] > 0
    assert any("Only 4 papers" in w for w in result["warnings"])
    assert any("alpha equals beta" in w for w in result["warnings"])


def _shaped_corpus():
    """24 papers. "Transformer" is in 16 (umbrella). "Swin Transformer" (8 papers)
    and "U-Net" (8 papers) meet once: by chance ~2.7 joint papers were expected.
    "LSTM" and "IMDB" are rare (2 papers) and meet once: ~0.17 expected."""
    recs = []
    for i in range(24):
        methods, datasets = [], []
        if i < 16:
            methods.append("Transformer")
        if 0 <= i < 8:
            methods.append("Swin Transformer")
        if 7 <= i < 15:
            methods.append("U-Net")
        if i in (20, 21):
            methods.append("LSTM")
        if i in (21, 22):
            datasets.append("IMDB")
        datasets.append("ImageNet" if i % 2 else "CIFAR-10")
        lim = ["Swin Transformer is rarely combined with U-Net for medical data."] if i == 3 else []
        recs.append(rec(str(i), methods, datasets, limitations=lim, year=2018 + i % 5))
    return recs


def test_novelty_is_measured_against_chance():
    result = gd.find_gaps(_shaped_corpus(), gd.GapConfig(alpha=0.0, beta=0.1))
    by_pair = {frozenset((g["concept_a"]["name"], g["concept_b"]["name"])): g for g in result["candidates"]}
    swin_unet = by_pair[frozenset(("Swin Transformer", "U-Net"))]
    assert swin_unet["observed_papers"] == 1 and swin_unet["expected_papers"] > 2
    assert swin_unet["scores"]["novelty_N"] > 0.6
    # Two rare concepts meeting once is MORE than chance: not novel.
    rare = by_pair.get(frozenset(("LSTM", "IMDB")))
    assert rare is None or rare["scores"]["novelty_N"] == 0
    assert result["candidates"][0] is swin_unet


def test_umbrella_concepts_are_not_gap_candidates():
    result = gd.find_gaps(_shaped_corpus(), gd.GapConfig(alpha=0.0, beta=1.0))
    assert "Transformer" in result["graph"]["umbrella_concepts"]
    assert all("Transformer" not in (g["concept_a"]["name"], g["concept_b"]["name"]) for g in result["candidates"])


def test_evidence_must_be_about_the_pair():
    records = [
        rec("1", ["Swin Transformer", "U-Net"], ["CIFAR-10"],
            limitations=["Swin Transformer with U-Net needs large data."]),          # both -> 1.0
        rec("2", ["Swin Transformer", "U-Net"], ["ImageNet"],
            limitations=["Swin Transformer is slow."]),                              # one, paper has other -> 0.5
        rec("3", ["Swin Transformer"], ["ImageNet"], limitations=["Swin Transformer is costly."]),  # unrelated -> 0
        rec("4", ["U-Net"], ["CIFAR-10"]),
    ]
    mapping, _ = gd.normalise_concepts(records)
    graph = gd.build_concept_graph(records, mapping)
    gap = gd.rank_candidates(graph, [("method:Swin Transformer", "method:U-Net")], records, 0, 1,
                             gd.GapConfig(min_concept_papers=1))[0]
    weights = {e["paper_id"]: e["weight"] for e in gap["evidence"]}
    assert weights == {"1": 1.0, "2": 0.5}
    assert gap["scores"]["limitations_L"] == 0.75


def test_impossible_pairs_and_building_blocks_are_not_gaps():
    from services import vocab

    assert not vocab.dataset_supports("CIFAR-100", "Semantic segmentation")
    assert not vocab.dataset_supports("JFT-300M", "Object detection")
    assert vocab.dataset_supports("ACDC", "Semantic segmentation")      # via medical image segmentation
    assert vocab.dataset_supports("MS COCO", "Object detection")
    assert vocab.dataset_supports("SomeNewDataset", "Object detection")  # unknown: not restricted
    corpus = _shaped_corpus()
    for r in corpus[:12]:
        r["fields"]["tasks"] = ["Semantic segmentation"]
        r["fields"]["methods"].append("Attention mechanism")
    result = gd.find_gaps(corpus, gd.GapConfig(alpha=0.0, beta=1.0))
    names = [{g["concept_a"]["name"], g["concept_b"]["name"]} for g in result["candidates"]]
    assert not any({"CIFAR-10", "Semantic segmentation"} == n for n in names)
    assert not any("Attention mechanism" in n for n in names)
    assert all(g["scores"]["novelty_N"] >= 0.2 for g in result["candidates"])
    assert result["graph"]["excluded_not_meaningful"] > 0


def test_detectors_need_detection_datasets_and_backbones_are_alternatives():
    from services import vocab

    assert not vocab.method_fits_dataset("Faster R-CNN", "CIFAR-10")
    assert vocab.method_fits_dataset("Faster R-CNN", "MS COCO")
    assert vocab.method_fits_dataset("U-Net", "ACDC")
    assert vocab.method_fits_dataset("ResNet", "CIFAR-10")          # general-purpose: not restricted
    assert vocab.method_fits_dataset("Faster R-CNN", "NewDataset")  # unknown dataset: not restricted
    assert vocab.substitutes("ResNet", "MobileNet")
    assert not vocab.substitutes("ResNet", "Faster R-CNN")


def test_one_sided_evidence_must_name_the_rarer_concept():
    records = [rec(str(i), ["ResNet"]) for i in range(1, 6)] + [
        rec("6", ["ResNet"], ["JFT-300M"], limitations=["BN in a ResNet-50 does not scale."]),
        rec("7", ["DeiT"], ["JFT-300M"]),
    ]
    mapping, _ = gd.normalise_concepts(records)
    graph = gd.build_concept_graph(records, mapping)
    gap = gd.rank_candidates(graph, [("method:ResNet", "dataset:JFT-300M")], records, 0, 1,
                             gd.GapConfig(min_concept_papers=1))[0]
    assert gap["evidence"] == []   # the sentence is about ResNet (common), not the pair


def test_one_finding_is_listed_once():
    shared = [{"paper_id": "p", "field": "limitations", "text": "DeiT cannot be applied directly.", "weight": 0.5, "match": "x"}]

    def g(a, b, s, ev):
        return {"concept_a": {"name": a, "type": "method"}, "concept_b": {"name": b, "type": "task"},
                "scores": {"total_S": s}, "evidence": list(ev), "reasons": [], "statement": "gap."}

    ranked = [g("DeiT", "Semantic segmentation", 0.4, shared), g("DeiT", "MS COCO", 0.35, shared),
              g("ResNet", "CIFAR-10", 0.3, []), g("DeiT", "Object detection", 0.33, shared)]
    out = gd.group_shared_evidence(ranked)
    assert [x["concept_b"]["name"] for x in out] == ["Semantic segmentation", "CIFAR-10"]
    assert [o["name"] for o in out[0]["also_with"]] == ["MS COCO", "Object detection"]


def test_common_concept_counts_when_sentence_names_the_others_setting():
    records = [rec(str(i), ["Vision Transformer"]) for i in range(1, 6)] + [
        rec("6", ["Vision Transformer"], ["ChestX-ray14"],
            limitations=["Vision Transformer has a high memory cost on medical images."]),
        rec("7", ["CNN"], ["ChestX-ray14"]),
    ]
    mapping, _ = gd.normalise_concepts(records)
    graph = gd.build_concept_graph(records, mapping)
    gap = gd.rank_candidates(graph, [("method:Vision Transformer", "dataset:ChestX-ray14")], records, 0, 1,
                             gd.GapConfig(min_concept_papers=1))[0]
    assert [e["paper_id"] for e in gap["evidence"]] == ["6"]


def test_labels_csv_uses_agreed_rows_and_skips_example(tmp_path):
    from evaluation.evaluate_gaps import load_labels

    p = tmp_path / "labels_final.csv"
    p.write_text("concept_a,concept_b,labeller,source_paper,reason,agreed\n"
                 "ViT,Edge deployment,a,,EXAMPLE ROW - delete me,yes\n"
                 "DeiT,Object detection,a,,x,yes\n"
                 "ResNet,JFT-300M,a,,x,no\n", encoding="utf-8")
    assert load_labels(p) == [["DeiT", "Object detection"]]
