"""
ResearchLens - shared research vocabulary.

Known methods, datasets, tasks and metrics, each with the alias spellings
that papers use for them. Used by:

  * structured_extraction.py - to spot concepts in paper text
  * gap_discovery.py         - as the alias dictionary (step 1 of
                               semantic concept normalisation)
  * comparison.py            - to match a method name to papers

Add entries freely: the canonical name is the dict key, the list holds
every spelling that should map to it (case is handled by the matcher).
"""
from __future__ import annotations

import re
from functools import lru_cache

METHODS: dict[str, list[str]] = {
    "CNN": ["CNN", "convolutional neural network", "convolutional network", "ConvNet"],
    "RNN": ["RNN", "recurrent neural network"],
    "LSTM": ["LSTM", "long short-term memory", "long short term memory"],
    "GRU": ["GRU", "gated recurrent unit"],
    "Transformer": ["Transformer", "transformer model", "transformer architecture"],
    "Vision Transformer": ["Vision Transformer", "ViT", "vision transformers"],
    "Swin Transformer": ["Swin Transformer", "Swin"],
    "DeiT": ["DeiT", "data-efficient image transformer"],
    "PVT": ["PVT", "Pyramid Vision Transformer"],
    "MobileViT": ["MobileViT"],
    "LeViT": ["LeViT"],
    "CvT": ["CvT", "Convolutional vision Transformer"],
    "T2T-ViT": ["T2T-ViT", "Tokens-to-Token ViT"],
    "CaiT": ["CaiT"],
    "CoAtNet": ["CoAtNet"],
    "MLP-Mixer": ["MLP-Mixer", "Mixer"],
    "ConvNeXt": ["ConvNeXt"],
    "DenseNet": ["DenseNet"],
    "MobileNet": ["MobileNet", "MobileNetV2", "MobileNetV3"],
    "DETR": ["DETR", "DEtection TRansformer"],
    "Deformable DETR": ["Deformable DETR"],
    "Mask R-CNN": ["Mask R-CNN"],
    "SegFormer": ["SegFormer"],
    "TransUNet": ["TransUNet"],
    "Swin-Unet": ["Swin-Unet", "Swin-UNet"],
    "UNETR": ["UNETR"],
    "CLIP": ["CLIP"],
    # Not "MAE": that is also mean absolute error (a metric).
    "Masked Autoencoder": ["masked autoencoder", "masked autoencoders"],
    "BEiT": ["BEiT"],
    "DINO": ["DINO"],
    "SimCLR": ["SimCLR"],
    "MoCo": ["MoCo", "momentum contrast"],
    "Self-supervised learning": ["self-supervised learning", "self-supervised pre-training", "self-supervision"],
    "Contrastive learning": ["contrastive learning", "contrastive loss"],
    "BERT": ["BERT"],
    "RoBERTa": ["RoBERTa"],
    "GPT": ["GPT", "GPT-2", "GPT-3", "GPT-4"],
    "T5": ["T5"],
    "Sentence-BERT": ["Sentence-BERT", "SBERT", "Sentence BERT"],
    "LLM": ["LLM", "large language model"],
    "RAG": ["RAG", "retrieval-augmented generation", "retrieval augmented generation"],
    "GAN": ["GAN", "generative adversarial network"],
    "VAE": ["VAE", "variational autoencoder"],
    "Autoencoder": ["autoencoder", "auto-encoder"],
    "Diffusion model": ["diffusion model", "denoising diffusion"],
    "GNN": ["GNN", "graph neural network"],
    "GCN": ["GCN", "graph convolutional network"],
    "ResNet": ["ResNet", "residual network", "residual net", "residual learning", "deep residual learning",
               "residual learning framework"],
    "BART": ["BART"],
    "DPR": ["DPR", "dense passage retriever", "dense passage retrieval"],
    "ELMo": ["ELMo"],
    "EfficientNet": ["EfficientNet"],
    "VGG": ["VGG", "VGG-16", "VGG-19"],
    "U-Net": ["U-Net", "UNet"],
    "YOLO": ["YOLO"],
    "Faster R-CNN": ["Faster R-CNN", "Faster RCNN"],
    "MLP": ["MLP", "multilayer perceptron", "multi-layer perceptron"],
    "SVM": ["SVM", "support vector machine"],
    "Random Forest": ["random forest"],
    "Decision Tree": ["decision tree"],
    "XGBoost": ["XGBoost"],
    "Logistic Regression": ["logistic regression"],
    "Naive Bayes": ["naive Bayes", "naïve Bayes"],
    "k-NN": ["k-NN", "kNN", "k-nearest neighbor", "k-nearest neighbour", "k nearest neighbors"],
    "Reinforcement Learning": ["reinforcement learning"],
    "DQN": ["DQN", "deep Q-network", "deep Q network"],
    "Transfer Learning": ["transfer learning"],
    "Federated Learning": ["federated learning"],
    "Knowledge Distillation": ["knowledge distillation"],
    "Attention mechanism": ["attention mechanism", "self-attention"],
    "Word2Vec": ["Word2Vec", "word2vec"],
    "TF-IDF": ["TF-IDF", "TFIDF"],
    "BM25": ["BM25"],
    "LoRA": ["LoRA", "low-rank adaptation"],
    "Quantum ML": ["quantum machine learning", "QML"],
}

DATASETS: dict[str, list[str]] = {
    "CIFAR-10": ["CIFAR-10", "CIFAR10"],
    "CIFAR-100": ["CIFAR-100", "CIFAR100"],
    "ImageNet-21k": ["ImageNet-21k", "ImageNet-22k", "ImageNet21k"],
    "ImageNet": ["ImageNet", "ILSVRC", "ImageNet-1k"],
    "JFT-300M": ["JFT-300M", "JFT"],
    "MNIST": ["MNIST"],
    "Fashion-MNIST": ["Fashion-MNIST", "FashionMNIST"],
    "MS COCO": ["MS COCO", "MSCOCO", "COCO"],
    "Pascal VOC": ["Pascal VOC", "PASCAL VOC", "VOC"],
    "Cityscapes": ["Cityscapes"],
    "ADE20K": ["ADE20K", "ADE20k"],
    "Synapse": ["Synapse multi-organ", "Synapse"],
    "ACDC": ["ACDC"],
    "BTCV": ["BTCV", "Beyond the Cranial Vault"],
    "MSD": ["Medical Segmentation Decathlon"],
    "ISBI": ["ISBI"],
    "KITTI": ["KITTI"],
    "SQuAD": ["SQuAD"],
    "GLUE": ["GLUE"],
    "SuperGLUE": ["SuperGLUE"],
    "Natural Questions": ["Natural Questions"],
    "WebQuestions": ["WebQuestions"],
    "CuratedTrec": ["CuratedTrec", "CuratedTREC"],
    "FEVER": ["FEVER"],
    "MultiNLI": ["MultiNLI", "MNLI"],
    "VTAB": ["VTAB"],
    "Oxford-IIIT Pets": ["Oxford-IIIT Pets", "Oxford-IIIT Pet"],
    "Oxford Flowers-102": ["Oxford Flowers-102", "Flowers-102"],
    "BooksCorpus": ["BooksCorpus"],
    "TriviaQA": ["TriviaQA"],
    "HotpotQA": ["HotpotQA"],
    "MS MARCO": ["MS MARCO", "MSMARCO"],
    "WikiText-103": ["WikiText-103", "WikiText"],
    "Penn Treebank": ["Penn Treebank"],
    "IMDB": ["IMDB"],
    "SST-2": ["SST-2", "Stanford Sentiment Treebank"],
    "CoNLL-2003": ["CoNLL-2003", "CoNLL 2003"],
    "WMT": ["WMT"],
    "LibriSpeech": ["LibriSpeech"],
    "ChestX-ray14": ["ChestX-ray14", "ChestX-ray8", "NIH chest X-ray"],
    "MIMIC-III": ["MIMIC-III", "MIMIC III"],
    "BraTS": ["BraTS"],
    "ISIC": ["ISIC"],
    "UCI": ["UCI repository", "UCI Machine Learning Repository"],
}

TASKS: dict[str, list[str]] = {
    "Image classification": ["image classification"],
    "Object detection": ["object detection"],
    "Semantic segmentation": ["semantic segmentation", "image segmentation"],
    "Instance segmentation": ["instance segmentation"],
    "Medical image segmentation": ["medical image segmentation", "organ segmentation", "tumor segmentation",
                                   "tumour segmentation"],
    "Medical imaging": ["medical imaging", "medical image analysis", "medical image"],
    "Question answering": ["question answering"],
    "Machine translation": ["machine translation"],
    "Text summarization": ["text summarization", "summarisation", "summarization"],
    "Sentiment analysis": ["sentiment analysis"],
    "Named entity recognition": ["named entity recognition", "NER"],
    "Text classification": ["text classification"],
    "Information retrieval": ["information retrieval", "document retrieval", "passage retrieval"],
    "Speech recognition": ["speech recognition"],
    "Recommendation": ["recommender system", "recommendation system"],
    "Fact verification": ["fact verification", "fact checking", "fact-checking"],
    "Natural language inference": ["natural language inference", "textual entailment"],
    "Text generation": ["text generation", "language generation", "question generation"],
    "Anomaly detection": ["anomaly detection", "intrusion detection"],
    "Time-series forecasting": ["time series forecasting", "time-series forecasting"],
    "Edge deployment": ["edge device", "edge deployment", "mobile device", "lightweight hardware", "embedded device"],
    "Autonomous driving": ["autonomous driving", "self-driving"],
    "Language modelling": ["language modeling", "language modelling"],
    "Literature analysis": ["literature review", "research paper analysis", "scientific literature"],
}

METRICS: dict[str, list[str]] = {
    "Accuracy": ["accuracy"],
    "Precision": ["precision"],
    "Recall": ["recall"],
    "F1": ["F1", "F1-score", "F-score", "F1 score"],
    "AUC": ["AUC", "ROC-AUC", "AUROC"],
    "mAP": ["mAP", "mean average precision"],
    "IoU": ["IoU", "intersection over union"],
    "Dice": ["Dice coefficient", "Dice score"],
    "BLEU": ["BLEU"],
    "ROUGE": ["ROUGE"],
    "Exact Match": ["exact match"],
    "Perplexity": ["perplexity"],
    "RMSE": ["RMSE", "root mean squared error"],
    "MAE": ["MAE", "mean absolute error"],
    "Latency": ["latency", "inference time"],
}

# "is a kind of" links. A pair like (Vision Transformer, Transformer) is one
# concept and its family, not two separate ideas, so it is never a gap.
PARENTS: dict[str, str] = {
    "Vision Transformer": "Transformer",
    "BERT": "Transformer",
    "RoBERTa": "BERT",
    "GPT": "Transformer",
    "T5": "Transformer",
    "Sentence-BERT": "BERT",
    "LLM": "Transformer",
    "ResNet": "CNN",
    "VGG": "CNN",
    "DenseNet": "CNN",
    "MobileNet": "CNN",
    "ConvNeXt": "CNN",
    "Swin Transformer": "Vision Transformer",
    "DeiT": "Vision Transformer",
    "PVT": "Vision Transformer",
    "MobileViT": "Vision Transformer",
    "LeViT": "Vision Transformer",
    "CvT": "Vision Transformer",
    "T2T-ViT": "Vision Transformer",
    "CaiT": "Vision Transformer",
    "Deformable DETR": "DETR",
    "DETR": "Transformer",
    "SegFormer": "Transformer",
    "Mask R-CNN": "Faster R-CNN",
    "MoCo": "Contrastive learning",
    "SimCLR": "Contrastive learning",
    "Contrastive learning": "Self-supervised learning",
    "Masked Autoencoder": "Self-supervised learning",
    "BEiT": "Self-supervised learning",
    "DINO": "Self-supervised learning",
    "Medical image segmentation": "Semantic segmentation",
    "EfficientNet": "CNN",
    "BART": "Transformer",
    "DPR": "BERT",
    "U-Net": "CNN",
    "YOLO": "CNN",
    "Faster R-CNN": "CNN",
    "LSTM": "RNN",
    "GRU": "RNN",
    "GCN": "GNN",
    "VAE": "Autoencoder",
    "DQN": "Reinforcement Learning",
    "Random Forest": "Decision Tree",
    "XGBoost": "Decision Tree",
    "CIFAR-100": "CIFAR-10",
    "ImageNet-21k": "ImageNet",
    "SST-2": "GLUE",
}


# "is a part of" links: attention is a component of every Transformer.
PARTS: dict[str, str] = {
    "Attention mechanism": "Transformer",
}


# Building blocks used inside most architectures. They are real concepts, but
# "X + attention" is not a research direction, so they never form gap pairs.
COMPONENTS: set[str] = {"Attention mechanism", "MLP", "Transfer Learning", "Autoencoder"}

# Which tasks a dataset has labels for. A dataset-task pair outside this list
# (CIFAR-100 + semantic segmentation) cannot be studied, so it is not a gap.
# Datasets not listed here are not restricted.
DATASET_TASKS: dict[str, set[str]] = {
    "CIFAR-10": {"Image classification"},
    "CIFAR-100": {"Image classification"},
    "ImageNet": {"Image classification", "Object detection"},  # ILSVRC also has a detection track
    "ImageNet-21k": {"Image classification"},
    "JFT-300M": {"Image classification"},
    "VTAB": {"Image classification"},
    "MNIST": {"Image classification"},
    "Fashion-MNIST": {"Image classification"},
    "Oxford-IIIT Pets": {"Image classification"},
    "Oxford Flowers-102": {"Image classification"},
    "MS COCO": {"Object detection", "Instance segmentation", "Semantic segmentation"},
    "Pascal VOC": {"Object detection", "Semantic segmentation", "Image classification"},
    "ADE20K": {"Semantic segmentation"},
    "Cityscapes": {"Semantic segmentation", "Instance segmentation", "Autonomous driving"},
    "KITTI": {"Object detection", "Autonomous driving"},
    "Synapse": {"Medical image segmentation"},
    "ACDC": {"Medical image segmentation"},
    "BTCV": {"Medical image segmentation"},
    "MSD": {"Medical image segmentation"},
    "BraTS": {"Medical image segmentation"},
    "ISBI": {"Medical image segmentation"},
    "ChestX-ray14": {"Image classification", "Medical imaging"},
    "SQuAD": {"Question answering"},
    "Natural Questions": {"Question answering"},
    "TriviaQA": {"Question answering"},
    "IMDB": {"Sentiment analysis", "Text classification"},
    "SST-2": {"Sentiment analysis", "Text classification"},
    "CoNLL-2003": {"Named entity recognition"},
}


# Methods built for particular tasks. A detector cannot be evaluated on a
# classification-only dataset (Faster R-CNN + CIFAR-10), so such a
# method-dataset pair is impossible, not a gap. Methods not listed are
# general-purpose and not restricted.
METHOD_TASKS: dict[str, set[str]] = {
    "Faster R-CNN": {"Object detection", "Instance segmentation"},
    "Mask R-CNN": {"Object detection", "Instance segmentation"},
    "YOLO": {"Object detection"},
    "DETR": {"Object detection"},
    "Deformable DETR": {"Object detection"},
    "U-Net": {"Semantic segmentation", "Medical image segmentation"},
    "Swin-Unet": {"Semantic segmentation", "Medical image segmentation"},
    "SegFormer": {"Semantic segmentation"},
}

# General-purpose backbones. Two of them are alternatives you choose between
# (ResNet OR MobileNet), not two ideas to combine, so a backbone-backbone pair
# is not a gap.
BACKBONES: set[str] = {
    "CNN", "ResNet", "VGG", "DenseNet", "MobileNet", "ConvNeXt", "EfficientNet",
    "Vision Transformer", "Swin Transformer", "DeiT", "PVT", "MobileViT", "LeViT",
    "CvT", "T2T-ViT", "CaiT",
}


def method_fits_dataset(method: str, dataset: str) -> bool:
    """False only when both sides are restricted and share no task."""
    method_tasks = METHOD_TASKS.get(method)
    if method_tasks is None or dataset not in DATASET_TASKS:
        return True
    return any(dataset_supports(dataset, t) for t in method_tasks)


def context_terms(name: str) -> set[str]:
    """Words that place a sentence in a concept's setting: its own name, its
    family, and the tasks it is for (ChestX-ray14 -> Medical imaging)."""
    return {name} | ancestors(name) | DATASET_TASKS.get(name, set()) | METHOD_TASKS.get(name, set())


def substitutes(a: str, b: str) -> bool:
    return a in BACKBONES and b in BACKBONES


def dataset_supports(dataset: str, task: str) -> bool:
    """False only when the dataset is known NOT to have labels for the task.
    A task counts as supported if it, or a more specific kind of it, is listed
    (ACDC supports Medical image segmentation, a kind of Semantic segmentation)."""
    supported = DATASET_TASKS.get(dataset)
    if supported is None:
        return True
    return any(task == t or task in ancestors(t) for t in supported)


def ancestors(name: str) -> set[str]:
    out, seen = set(), name
    while seen in PARENTS and PARENTS[seen] not in out:
        seen = PARENTS[seen]
        out.add(seen)
    return out


def same_family(a: str, b: str) -> bool:
    """True if one concept is a kind of, or a part of, the other
    (ViT / Transformer, attention / BERT)."""
    if a in ancestors(b) or b in ancestors(a):
        return True
    for part, whole in ((a, b), (b, a)):
        if part in PARTS and (PARTS[part] == whole or PARTS[part] in ancestors(whole)):
            return True
    return False


VOCABULARIES = {
    "methods": METHODS,
    "datasets": DATASETS,
    "tasks": TASKS,
    "metrics": METRICS,
}

# Concept "type" used in the gap graph, per record field.
FIELD_TYPES = {"methods": "method", "datasets": "dataset", "tasks": "task", "metrics": "metric"}


def simple_key(term: str) -> str:
    """Lower-case, strip punctuation at the ends, collapse whitespace,
    drop a trailing plural 's' (CNNs -> cnn)."""
    key = re.sub(r"\s+", " ", term.strip().lower())
    key = key.strip(" .,;:()[]\"'")
    if len(key) > 3 and key.endswith("s") and not key.endswith("ss"):
        key = key[:-1]
    return key


@lru_cache(maxsize=None)
def alias_index(field: str) -> dict[str, str]:
    """simple_key(alias) -> canonical name, for one field."""
    index: dict[str, str] = {}
    for canonical, aliases in VOCABULARIES.get(field, {}).items():
        index[simple_key(canonical)] = canonical
        for alias in aliases:
            index[simple_key(alias)] = canonical
    return index


def canonical(field: str, term: str) -> str | None:
    """Canonical vocabulary name for a term, or None if it is not known."""
    return alias_index(field).get(simple_key(term))


def _pattern(alias: str, field: str | None = None) -> re.Pattern:
    # Short acronyms (CNN, ViT, NER) must match case-sensitively, otherwise
    # "ner" inside "inner" or "rag" inside "ragged" would match.
    flags = 0 if len(alias) <= 5 else re.IGNORECASE
    # For datasets a version suffix is a different dataset (ImageNet-21k is not
    # ImageNet); for methods it is not (ResNet-50 is ResNet).
    tail = r"(?![A-Za-z0-9])(?!-\d)" if field == "datasets" else r"(?![A-Za-z0-9])"
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"s?" + tail, flags)


@lru_cache(maxsize=None)
def _compiled(field: str) -> list[tuple[str, re.Pattern]]:
    out = []
    for canonical_name, aliases in VOCABULARIES.get(field, {}).items():
        for alias in sorted(set(aliases + [canonical_name]), key=len, reverse=True):
            out.append((canonical_name, _pattern(alias, field)))
    return out


def find_terms(field: str, text: str) -> list[tuple[str, int]]:
    """Every known concept of `field` found in `text`, as
    (canonical name, character offset of first match), in order of offset."""
    found: dict[str, int] = {}
    for canonical_name, pattern in _compiled(field):
        match = pattern.search(text)
        if match and (canonical_name not in found or match.start() < found[canonical_name]):
            found[canonical_name] = match.start()
    return sorted(found.items(), key=lambda item: item[1])


def mentions(term: str, text: str, field: str | None = None) -> bool:
    """True if `text` mentions `term` or any known alias of it."""
    aliases = [term]
    for fld in ([field] if field else VOCABULARIES):
        canon = canonical(fld, term)
        if canon:
            aliases += VOCABULARIES[fld][canon] + [canon]
            break
    return any(_pattern(alias).search(text) for alias in set(aliases))
