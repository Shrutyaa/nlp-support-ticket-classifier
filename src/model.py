"""Text preprocessing and a Multinomial Naive Bayes classifier.

Implemented with numpy only, no scikit-learn, so every step of the
maths is visible: tokenisation, vocabulary building, word counts,
class priors, smoothed word likelihoods and log-space prediction.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

STOPWORDS = {
    "a", "an", "the", "i", "me", "my", "we", "you", "your", "it", "is",
    "are", "was", "were", "be", "been", "to", "of", "on", "in", "for",
    "and", "or", "but", "if", "so", "at", "by", "with", "from", "this",
    "that", "have", "has", "had", "do", "does", "did", "can", "could",
    "please", "thanks", "thank", "hello", "hi", "team", "good", "morning",
    "kind", "regards", "advise", "help",
}

_TOKEN_RE = re.compile(r"[a-z]+")


def stem(word: str) -> str:
    """Very small suffix stemmer, enough for this synthetic vocabulary."""
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, extract word tokens, drop stopwords, apply stemming."""
    return [stem(tok) for tok in _TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


class MultinomialNaiveBayes:
    """Multinomial Naive Bayes over word counts with Laplace smoothing."""

    def __init__(self, alpha: float = 1.0, min_df: int = 2) -> None:
        self.alpha = alpha
        self.min_df = min_df
        self.classes_: list[str] = []
        self.vocabulary_: dict[str, int] = {}
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: np.ndarray | None = None

    def _count_matrix(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), len(self.vocabulary_)), dtype=float)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                col = self.vocabulary_.get(token)
                if col is not None:
                    matrix[row, col] += 1.0
        return matrix

    def fit(self, texts: list[str], labels: list[str]) -> "MultinomialNaiveBayes":
        self.classes_ = sorted(set(labels))
        doc_freq: Counter[str] = Counter()
        for text in texts:
            doc_freq.update(set(tokenize(text)))
        vocab = sorted(tok for tok, df in doc_freq.items() if df >= self.min_df)
        self.vocabulary_ = {tok: i for i, tok in enumerate(vocab)}

        counts = self._count_matrix(texts)
        label_index = {label: i for i, label in enumerate(self.classes_)}
        y = np.array([label_index[label] for label in labels])

        class_counts = np.array([(y == i).sum() for i in range(len(self.classes_))], dtype=float)
        self.class_log_prior_ = np.log(class_counts / class_counts.sum())

        # Word counts per class, then Laplace-smoothed likelihoods.
        feature_counts = np.zeros((len(self.classes_), len(vocab)), dtype=float)
        for i in range(len(self.classes_)):
            feature_counts[i] = counts[y == i].sum(axis=0)
        smoothed = feature_counts + self.alpha
        self.feature_log_prob_ = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        return self

    def predict(self, texts: list[str]) -> list[str]:
        if self.class_log_prior_ is None or self.feature_log_prob_ is None:
            raise RuntimeError("Model must be fitted before predict is called.")
        counts = self._count_matrix(texts)
        log_scores = counts @ self.feature_log_prob_.T + self.class_log_prior_
        return [self.classes_[i] for i in np.argmax(log_scores, axis=1)]


def classification_metrics(
    y_true: list[str], y_pred: list[str], classes: list[str]
) -> dict:
    """Accuracy, macro F1, per-class precision/recall/F1 and confusion matrix."""
    index = {label: i for i, label in enumerate(classes)}
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        confusion[index[true_label], index[pred_label]] += 1

    accuracy = float(np.trace(confusion) / confusion.sum()) if confusion.sum() else 0.0
    per_class: dict[str, dict] = {}
    f1_scores = []
    for i, label in enumerate(classes):
        tp = int(confusion[i, i])
        fp = int(confusion[:, i].sum() - tp)
        fn = int(confusion[i, :].sum() - tp)
        support = int(confusion[i, :].sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f1_scores.append(f1)
        per_class[label] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "support": support,
        }
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(np.mean(f1_scores)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }
