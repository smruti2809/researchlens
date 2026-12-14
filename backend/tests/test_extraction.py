"""[Member 1] Structured extraction v2 (heuristic path, no API key)."""
from __future__ import annotations

from services import structured_extraction as se
from tests.conftest import PAPER_TEXT

TEXT = "\n".join(PAPER_TEXT)


def test_lists_evidence_and_year():
    fields = se.extract_fields(TEXT, TEXT)
    assert fields["extractor"] == "heuristic"
    assert fields["year"] == 2023
    assert "CNN" in fields["methods"]
    assert "ChestX-ray14" in fields["datasets"]
    assert "Medical imaging" in fields["tasks"]
    assert {"Accuracy", "F1"} <= set(fields["metrics"])
    assert any("computational cost" in s for s in fields["limitations"])
    assert any("future work" in s.lower() for s in fields["future_work"])
    assert any("94.1%" in s for s in fields["results"])
    assert fields["problem"].startswith("We propose")
    # Every piece of evidence is real text from the paper.
    flat = " ".join(TEXT.split())
    for items in fields["evidence"].values():
        for item in items:
            assert item["text"].rstrip("…") in flat or item["text"].rstrip("…")[:80] in flat
    assert se.has_required_fields(fields)


def test_acronyms_do_not_match_inside_words():
    fields = se.extract_fields("The inner layers were ragged. We trained on Kaggle data.")
    assert "Named entity recognition" not in fields["tasks"]
    assert "RAG" not in fields["methods"]


def test_v1_records_are_upgraded():
    v1 = {"problem": "p", "method": "CNN; LSTM", "dataset": "MNIST", "metric": "", "limitations": "Slow."}
    out = se.as_record_fields(v1)
    assert out["methods"] == ["CNN", "LSTM"]
    assert out["datasets"] == ["MNIST"]
    assert out["limitations"] == ["Slow."]


# A paper laid out like the real BERT PDF (wording is our own), reproducing
# the mistakes the first real upload showed.
BERT_LIKE = """BERT: Pre-training of Deep Bidirectional Transformers for
Language Understanding
Jacob Devlin Ming-Wei Chang Kenton Lee Kristina Toutanova
Google AI Language
{jacobdevlin,mingweichang}@google.com
arXiv:1810.04805v2 [cs.CL] 24 May 2019
Abstract
We introduce a new language representation model called BERT, which stands for Bidirectional Encoder Representations from Transformers.
BERT obtains new state-of-the-art results on eleven tasks, pushing the GLUE score to 80.5% and SQuAD v1.1 question answering F1 to 93.2.
1 Introduction
Language model pre-training has been shown to help many tasks.
Vision research has shown the value of fine-tuning models pre-trained with ImageNet (Deng et al., 2009).
The major limitation is that standard language models are unidirectional.
BERT is evaluated on question answering with SQuAD and on GLUE.
2 Related Work
Earlier work used denoising autoencoder objectives (Hill et al., 2016).
ELMo uses LSTMs and helps sentiment analysis (Socher et al., 2013) and machine translation (McCann et al., 2017).
LSTM models were also used for language modeling.
3 BERT
BERT uses a multi-layer bidirectional Transformer encoder.
In all of our experiments, we mask 15% of all WordPiece tokens at random.
We fine-tune BERT for named entity recognition on CoNLL-2003.
4 Experiments
On GLUE, BERT outperforms OpenAI GPT on every task, including SST-2.
On CoNLL-2003, BERT achieves 92.8 F1 for named entity recognition.
Table 1 reports accuracy and F1 on the SQuAD development set.
5 Conclusion
Rich unsupervised pre-training is an integral part of many language understanding systems.
In future work, we plan to extend BERT to generation tasks.
References
Socher, R. et al. 2013. Recursive deep models for sentiment analysis over a sentiment treebank. ImageNet. LSTM.
"""


def test_reports_what_the_paper_uses_not_what_it_cites():
    f = se.extract_fields(BERT_LIKE, BERT_LIKE)
    assert f["title"] == "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    assert f["year"] == 2018
    assert f["methods"][0] == "BERT"
    assert "ImageNet" not in f["datasets"]                      # only cited in the intro
    assert not {"Autoencoder", "LSTM"} & set(f["methods"])        # related work only
    assert not {"Sentiment analysis", "Machine translation"} & set(f["tasks"])
    assert {"GLUE", "SQuAD", "CoNLL-2003"} <= set(f["datasets"])
    assert {"Question answering", "Named entity recognition"} <= set(f["tasks"])
    assert not any("mask 15%" in r for r in f["results"])        # method detail, not a result
    assert any("80.5%" in r for r in f["results"])
    assert any("generation tasks" in s for s in f["future_work"])
    bert = next(e for e in f["evidence"]["methods"] if e["value"] == "BERT")
    assert "@" not in bert["text"]                               # header lines are not one "sentence"


def test_citation_detector():
    assert se.has_citation("as shown by (Deng et al., 2009).")
    assert se.has_citation("following Peters et al. (2018a), we")
    assert se.has_citation("as in prior work [3, 7].")
    assert not se.has_citation("BERT achieves 93.2 F1 in 2018 experiments.")


def test_footnote_numbers_are_stripped():
    out = se.split_sentences("Intro text here today. 6 5The final model achieves 97% accuracy. 7For example, it trains fast on TPUs. Results in 2018 were good.")
    assert "The final model achieves 97% accuracy." in out
    assert "For example, it trains fast on TPUs." in out
    assert "Results in 2018 were good." in out


def test_dataset_names_captions_and_versions():
    text = ("Abstract\nWe propose ViT. We pre-train on the JFT-300M dataset and the ImageNet-21k dataset. "
            "The pre-training dataset is large. We evaluate on ImageNet.\n"
            "1 Introduction\nOur model ViT does well on ImageNet-21k and JFT-300M again.\n"
            "Right: a bottleneck building block for ResNet-50 fails to train.\n"
            "In this setting data size does not bottleneck the models.\n")
    f = se.extract_fields(text, text)
    assert "Pre-training" not in f["datasets"] and "pre-training" not in [d.lower() for d in f["datasets"]]
    assert {"JFT-300M", "ImageNet-21k"} <= set(f["datasets"])
    assert not any("bottleneck" in l for l in f["limitations"])   # caption + non-limitation


# Patterns seen in real arXiv PDFs (BERT, ResNet, ViT, RAG), reproduced in our own words.
def test_real_pdf_layout_quirks():
    from services import extraction

    raw = ("Published as a conference paper at ICLR 2021\n"
           "AN IMAGE IS WORTH MANY WORDS:\nTRANSFORMERS FOR IMAGES\n"
           "ABSTRACT\nWe show a pure transformer works well on image classiﬁcation tasks.\n"
           "1\nINTRODUCTION\nVision models are often convolutional.\n"
           "4.2\nCOMPARISON TO STATE OF THE ART\n"
           "We evaluate on Natural Questions [29] and TriviaQA [24] as datasets.\n"
           "Our models reach Natural Questions [29] accuracy of 44.5% and outperform baselines.\n"
           "Table 2 lists results on TriviaQA [24].\n"
           "Natural Questions and TriviaQA are both open-domain datasets used throughout.\n"
           "99.50 ± 0.06 99.42 ± 0.03 99.15 ± 0.03 99.37 ± 0.06 93.2 94.1\n")
    text = extraction.clean_text(raw)
    assert "classification" in text                       # ligature normalised
    f = se.extract_fields(text, text)
    assert f["title"] == "AN IMAGE IS WORTH MANY WORDS: TRANSFORMERS FOR IMAGES"
    assert "Image classification" in f["tasks"]
    assert {"Natural Questions", "TriviaQA"} <= set(f["datasets"])   # numbered citations count half
    assert not any(r.startswith("4.2") or "COMPARISON" in r for r in f["results"])
    assert not any("±" in r for r in f["results"])               # table row is not a result


def test_year_sources_in_order():
    cites = "We build on (Krizhevsky et al., 2012) and (Simonyan and Zisserman, 2014) and (He et al., 2016). " * 3
    # 1. arXiv id in the file name wins.
    assert se.extract_fields(cites, cites, filename="2201.03545.pdf")["year"] == 2022
    # 2. arXiv stamp in the text.
    assert se._guess_year("A ConvNet for the 2020s\\n" + cites + "\\narXiv:2201.03545v2 [cs.CV] 2 Mar 2022") == 2022
    # 3. venue line.
    assert se._guess_year("Published as a conference paper at ICLR 2021\\n" + cites) == 2021
    # 4. citation years are ignored: no other year left -> None, not 2012.
    assert se._guess_year(cites) is None
    assert se.year_from_arxiv_id("my notes 2024.pdf") is None


def test_proposed_method_names_must_be_real_names():
    assert se.clean_method_name("MobileViT block") == "MobileViT"
    assert se.clean_method_name("simple") == ""
    assert se.clean_method_name("pre-training task") == ""
    assert se.clean_method_name("masked image modeling task") == ""
    assert se.clean_method_name("TransUNet") == "TransUNet"
    t = ("Abstract\\nWe propose a simple, effective, and scalable form of a masked autoencoder for visual representation learning. "
         "We introduce a masked image modeling task to pretrain vision Transformers.\\n")
    methods = se.extract_fields(t, t)["methods"]
    assert "simple" not in methods and not any("task" in m for m in methods)
