"""Unit tests. Run from the project root:

    python3 -m unittest discover -s tests -v
"""
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import CLASSES, generate_tickets, stratified_split
from src.model import MultinomialNaiveBayes, classification_metrics, tokenize


class TestPreprocessing(unittest.TestCase):
    def test_tokenize_lowercases_and_removes_stopwords(self):
        tokens = tokenize("Please HELP, my Invoice was CHARGED twice!")
        self.assertIn("invoice", tokens)
        self.assertNotIn("please", tokens)
        self.assertNotIn("my", tokens)
        self.assertTrue(all(tok == tok.lower() for tok in tokens))

    def test_tokenize_stems_suffixes(self):
        self.assertIn("charg", tokenize("charged"))
        self.assertIn("crash", tokenize("crashes"))


class TestSyntheticData(unittest.TestCase):
    def test_generation_is_balanced_and_deterministic(self):
        first = generate_tickets(n_per_class=20, seed=42)
        second = generate_tickets(n_per_class=20, seed=42)
        self.assertEqual([t.text for t in first], [t.text for t in second])
        counts = Counter(t.label for t in first)
        self.assertEqual(set(counts), set(CLASSES))
        self.assertTrue(all(count == 20 for count in counts.values()))

    def test_stratified_split_keeps_class_balance(self):
        tickets = generate_tickets(n_per_class=50, seed=42)
        train, test = stratified_split(tickets, test_fraction=0.2, seed=42)
        self.assertEqual(len(train), 200)
        self.assertEqual(len(test), 50)
        self.assertTrue(all(count == 10 for count in Counter(t.label for t in test).values()))


class TestNaiveBayes(unittest.TestCase):
    def test_model_learns_separable_classes(self):
        texts = [
            "invoice payment refund charge bill",
            "refund my payment invoice please charge",
            "parcel delivery tracking courier package",
            "delivery parcel late tracking package courier",
        ]
        labels = ["billing", "billing", "delivery", "delivery"]
        model = MultinomialNaiveBayes(alpha=1.0, min_df=1).fit(texts, labels)
        self.assertEqual(model.predict(["please refund this invoice"]), ["billing"])
        self.assertEqual(model.predict(["where is my parcel tracking"]), ["delivery"])

    def test_unseen_words_do_not_crash_prediction(self):
        model = MultinomialNaiveBayes(alpha=1.0, min_df=1).fit(
            ["invoice refund", "parcel delivery"], ["billing", "delivery"]
        )
        prediction = model.predict(["zxqvbn unknownword"])
        self.assertEqual(len(prediction), 1)
        self.assertIn(prediction[0], {"billing", "delivery"})


class TestMetrics(unittest.TestCase):
    def test_metrics_and_confusion_matrix(self):
        y_true = ["billing", "billing", "delivery", "delivery"]
        y_pred = ["billing", "delivery", "delivery", "delivery"]
        metrics = classification_metrics(y_true, y_pred, ["billing", "delivery"])
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(metrics["per_class"]["billing"]["recall"], 0.5)
        self.assertEqual(metrics["per_class"]["delivery"]["precision"], round(2 / 3, 4))


if __name__ == "__main__":
    unittest.main()
