"""Run the full pipeline and write outputs/results.json plus the
confusion matrix CSV. Run from the project root:

    python3 -m src.pipeline
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from src.data import (
    CLASSES,
    MIXED_INTENT_PROB,
    WORD_DROPOUT_PROB,
    generate_tickets,
    stratified_split,
)
from src.model import MultinomialNaiveBayes, classification_metrics

SEED = 42
N_PER_CLASS = 200
TEST_FRACTION = 0.2
ALPHA = 1.0
MIN_DF = 2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def run() -> dict:
    tickets = generate_tickets(n_per_class=N_PER_CLASS, seed=SEED)
    train, test = stratified_split(tickets, test_fraction=TEST_FRACTION, seed=SEED)

    model = MultinomialNaiveBayes(alpha=ALPHA, min_df=MIN_DF)
    model.fit([t.text for t in train], [t.label for t in train])
    predictions = model.predict([t.text for t in test])
    metrics = classification_metrics([t.label for t in test], predictions, CLASSES)

    results = {
        "project": "nlp-support-ticket-classifier",
        "data": "synthetic tickets generated from templates, no real customer data",
        "seed": SEED,
        "split": "stratified random split, 80 percent train and 20 percent test",
        "classes": CLASSES,
        "n_tickets_total": len(tickets),
        "n_train": len(train),
        "n_test": len(test),
        "vocabulary_size": len(model.vocabulary_),
        "model": "Multinomial Naive Bayes (numpy implementation, no scikit-learn)",
        "alpha": ALPHA,
        "min_df": MIN_DF,
        "mixed_intent_prob": MIXED_INTENT_PROB,
        "word_dropout_prob": WORD_DROPOUT_PROB,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "per_class": metrics["per_class"],
        "confusion_matrix_labels": CLASSES,
        "confusion_matrix": metrics["confusion_matrix"],
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    with (OUTPUTS_DIR / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true_label"] + [f"pred_{label}" for label in CLASSES])
        for label, row in zip(CLASSES, metrics["confusion_matrix"]):
            writer.writerow([label] + row)
    return results


if __name__ == "__main__":
    outcome = run()
    print(f"Tickets: {outcome['n_tickets_total']} "
          f"(train {outcome['n_train']}, test {outcome['n_test']})")
    print(f"Vocabulary size: {outcome['vocabulary_size']}")
    print(f"Accuracy: {outcome['accuracy']}")
    print(f"Macro F1: {outcome['macro_f1']}")
    for label in CLASSES:
        stats = outcome["per_class"][label]
        print(f"  {label}: precision {stats['precision']}, "
              f"recall {stats['recall']}, f1 {stats['f1']}, support {stats['support']}")
    print("Wrote outputs/results.json and outputs/confusion_matrix.csv")
