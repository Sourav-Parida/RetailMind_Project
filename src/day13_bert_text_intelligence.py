"""Fine-tune DistilBERT using the Day 12 notebook model and review split."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from nltk.tokenize import RegexpTokenizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset

# Use the PyTorch backend for this notebook.
os.environ["USE_TF"] = "0"

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = ROOT / "models/day12_review_sentiment_notebook.joblib"
SENTIMENT_MODEL_DIR = ROOT / "models/day13_bert_sentiment"
ROUTER_MODEL_DIR = ROOT / "models/day13_bert_ticket_router"
REPORT_DIR = ROOT / "reports"
MODEL_NAME = "distilbert-base-uncased"
TICKET_MAX_PER_CLASS = 128
MAX_LENGTH = 128
EPOCHS = 1
SEED = 42


TICKET_LABELS = (
    "shipping_delivery",
    "returns_refunds",
    "product_quality",
    "general_product_feedback",
)

ROUTING_KEYWORDS = {
    "shipping_delivery": (
        "ship", "deliver", "arriv", "package", "shipment", "tracking", "late",
    ),
    "returns_refunds": (
        "refund", "return", "exchange", "money back", "replacement", "replace",
    ),
    "product_quality": (
        "broken", "defect", "quality", "damaged", "faulty", "broke",
        "stopped working", "fell apart", "poorly made",
    ),
}

def build_ticket_examples(review_texts, max_per_class=TICKET_MAX_PER_CLASS):
    """Create weakly labeled routing examples from review text.

    These rules create a demonstration dataset, not ground-truth ticket labels.
    """
    samples = {label: [] for label in TICKET_LABELS}
    for text in review_texts:
        normalized_text = text.lower()
        category = next(
            (
                label for label, keywords in ROUTING_KEYWORDS.items()
                if any(keyword in normalized_text for keyword in keywords)
            ),
            "general_product_feedback",
        )
        if len(samples[category]) < max_per_class:
            samples[category].append(text)

    counts = {label: len(texts) for label, texts in samples.items()}
    if min(counts.values()) < 3:
        raise ValueError(
            "Not enough review-derived examples for every ticket category. "
            f"Loaded counts: {counts}. Increase the Day 12 sample size or use a "
            "larger review CSV."
        )
    print(f"Weakly labeled ticket sample: {counts}")
    texts = [text for label in TICKET_LABELS for text in samples[label]]
    labels = [
        index
        for index, label in enumerate(TICKET_LABELS)
        for _ in samples[label]
    ]
    return texts, labels


def load_baseline():
    if not BASELINE_PATH.is_file():
        raise FileNotFoundError("Run and save the Day 12 notebook before running Day 13.")

    baseline = joblib.load(BASELINE_PATH)
    if "sentiment_split" not in baseline:
        raise ValueError("Rerun the updated Day 12 notebook to save the original split.")

    return baseline


def make_report(labels, predictions, class_names):
    return classification_report(
        labels, predictions, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0,
    )


def evaluate_baseline(baseline, test_reviews, test_labels):
    # Use exactly the text cleaning and feature mapping stored by Day 12.
    word_tokenizer = RegexpTokenizer(r"[a-z]+")
    stop_words = set(baseline["stop_words"])

    start = perf_counter()
    cleaned_test = [
        " ".join(word for word in word_tokenizer.tokenize(text.lower()) if word not in stop_words)
        for text in test_reviews
    ]
    features = baseline["vectorizer"].transform(cleaned_test)
    predictions = baseline["classifier"].predict(features)
    baseline_ms = 1000 * (perf_counter() - start) / len(test_labels)
    baseline_train = baseline["train_seconds"]
    return make_report(test_labels, predictions, baseline["labels"]), baseline_train, baseline_ms


class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length,
        )
        encoded["labels"] = self.labels[index]
        return encoded


def fine_tune(split, class_names, tokenizer, model_dir, epochs):
    train_texts, test_texts, train_labels, test_labels = split
    train_data = ReviewDataset(train_texts, train_labels, tokenizer, MAX_LENGTH)
    test_data = ReviewDataset(test_texts, test_labels, tokenizer, MAX_LENGTH)

    # Start each task with pretrained weights and a new classification head.
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(class_names), id2label=dict(enumerate(class_names))
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(model_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=8,
            learning_rate=2e-5,
            save_strategy="no",
            report_to="none",
            seed=SEED,
        ),
        train_dataset=train_data,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    start = perf_counter()
    trainer.train()
    train_seconds = perf_counter() - start

    start = perf_counter()
    predictions = trainer.predict(test_data).predictions.argmax(axis=1)
    predict_ms = 1000 * (perf_counter() - start) / len(test_labels)

    model.config.review_max_length = MAX_LENGTH
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(model_dir)
    report = make_report(test_labels, predictions, class_names)
    return report, train_seconds, predict_ms


def train_text_intelligence(epochs=EPOCHS):
    baseline = load_baseline()
    sentiment_split = baseline["sentiment_split"]
    train_reviews, test_reviews, _, test_labels = sentiment_split
    sentiment_labels = baseline["labels"]

    baseline_report, baseline_train, baseline_ms = evaluate_baseline(baseline, test_reviews, test_labels)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    bert_report, bert_train, bert_ms = fine_tune(
        sentiment_split, sentiment_labels, tokenizer, SENTIMENT_MODEL_DIR, epochs
    )

    ticket_texts, ticket_labels = build_ticket_examples(train_reviews)
    ticket_split = train_test_split(
        ticket_texts, ticket_labels, test_size=0.25, random_state=SEED,
        stratify=ticket_labels,
    )
    ticket_report, _, _ = fine_tune(
        ticket_split, TICKET_LABELS, tokenizer, ROUTER_MODEL_DIR, epochs
    )

    REPORT_DIR.mkdir(exist_ok=True)
    comparison = pd.DataFrame([
        ["TF-IDF", baseline_report["accuracy"], baseline_report["macro avg"]["f1-score"],
         baseline_train, baseline_ms],
        ["DistilBERT", bert_report["accuracy"], bert_report["macro avg"]["f1-score"],
         bert_train, bert_ms],
    ], columns=["model", "accuracy", "macro_f1", "train_seconds", "prediction_ms_per_review"])

    comparison["macro_f1_lift"] = comparison["macro_f1"] - comparison.loc[0, "macro_f1"]
    comparison.to_csv(REPORT_DIR / "day13_bert_comparison.csv", index=False)
    print(comparison.round(3).to_string(index=False))
    lift = comparison.loc[1, "macro_f1_lift"]
    print(f"DistilBERT macro-F1 lift: {lift:+.3f}")

    for report, labels, filename in (
        (baseline_report, sentiment_labels, "day13_classical_metrics.csv"),
        (bert_report, sentiment_labels, "day13_bert_metrics.csv"),
        (ticket_report, TICKET_LABELS, "day13_ticket_routing_metrics.csv"),
    ):
        table = pd.DataFrame(report).T.loc[list(labels)]
        table.to_csv(REPORT_DIR / filename, index_label="label")

    return {"baseline": baseline_report, "sentiment": bert_report, "ticket_routing": ticket_report}


def _predict(texts, model_dir):
    single = isinstance(texts, str)
    reviews = [texts] if single else list(texts)
    if not reviews:
        return []

    if not model_dir.is_dir():
        raise FileNotFoundError(f"Train the Day 13 model first: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    max_length = getattr(model.config, "review_max_length", model.config.max_length)
    results = []
    with torch.inference_mode():
        for start in range(0, len(reviews), 16):
            inputs = tokenizer(
                reviews[start:start + 16], truncation=True, padding=True,
                max_length=max_length, return_tensors="pt",
            ).to(device)
            scores, indices = model(**inputs).logits.softmax(dim=-1).max(dim=-1)
            results.extend(
                {"label": model.config.id2label[index], "confidence": score}
                for index, score in zip(indices.tolist(), scores.tolist())
            )
    return results[0] if single else results


def predict_sentiment(texts):
    """Predict sentiment for a review or a list of reviews."""
    return _predict(texts, SENTIMENT_MODEL_DIR)


def route_support_ticket(texts):
    """Predict the route for a ticket or a list of tickets."""
    return _predict(texts, ROUTER_MODEL_DIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    train_text_intelligence(epochs=args.epochs)


if __name__ == "__main__":
    main()
