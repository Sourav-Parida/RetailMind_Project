"""Train a TF-IDF and Logistic Regression baseline for Amazon reviews.

Place a review CSV in data/Amazon_Fine_Food_Review/Reviews.csv, then run:
    python src/day12_review_sentiment.py
"""

import argparse
import csv
from pathlib import Path

import joblib
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "Amazon_Fine_Food_Review" / "Reviews.csv"
MODEL_PATH = ROOT / "models" / "day12_review_sentiment.joblib"
METRICS_PATH = ROOT / "reports" / "day12_review_metrics.csv"
TERMS_PATH = ROOT / "reports" / "day12_informative_terms.csv"
LABELS = ("negative", "positive")
MAX_PER_CLASS = 3000
SEED = 42
TOKENIZER = RegexpTokenizer(r"[a-z]+")


def _english_stop_words():
    try:
        words = set(stopwords.words("english"))
    except LookupError as error:
        raise RuntimeError(
            "NLTK English stopwords are missing. Run "
            "`python -c \"import nltk; nltk.download('stopwords')\"`."
        ) from error
    return words - {"no", "not", "nor"}


def clean_text(text, stop_words=None):
    """Lowercase, tokenize, and remove English stopwords."""
    if stop_words is None:
        stop_words = _english_stop_words()
    tokens = TOKENIZER.tokenize(str(text).lower())
    return " ".join(token for token in tokens if token not in stop_words)


def load_reviews(csv_path, max_per_class=MAX_PER_CLASS):
    """Read Fine Food Reviews and collect a balanced sample of positive and negative reviews."""
    if max_per_class < 1:
        raise ValueError("max_per_class must be at least 1.")

    samples = {0: [], 1: []}
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            score = row["Score"]
            if score not in {"1", "2", "4", "5"}:
                continue
            label = int(score in {"4", "5"})
            text = f"{row['Summary'] or ''} {row['Text'] or ''}".strip()
            if text and len(samples[label]) < max_per_class:
                samples[label].append(text)
                if min(map(len, samples.values())) == max_per_class:
                    break

    counts = {LABELS[label]: len(texts) for label, texts in samples.items()}
    if min(map(len, samples.values())) < 3:
        raise ValueError(
            "Need at least three positive and three negative reviews for a "
            "stratified train/test split. "
            f"Loaded counts: {counts}"
        )
    print(f"Loaded balanced review sample: {counts}")
    texts = samples[0] + samples[1]
    labels = [0] * len(samples[0]) + [1] * len(samples[1])
    return texts, labels


def _find_dataset(dataset_path=None):
    path = ROOT / Path(dataset_path) if dataset_path else DATA_CSV
    if not path.is_file():
        raise FileNotFoundError(f"Review dataset CSV not found: {path}")
    return path


def fit_classical_baseline(x_train, y_train):
    """Fit the Day 12 TF-IDF and logistic regression model."""
    vectorizer = TfidfVectorizer(
        lowercase=False,
        ngram_range=(1, 2),
        max_features=20000,
        min_df=2,
        sublinear_tf=True,
    )
    train_features = vectorizer.fit_transform(x_train)
    classifier = LogisticRegression(max_iter=500, random_state=SEED)
    classifier.fit(train_features, y_train)
    return vectorizer, classifier


def train_model(dataset_path=None, max_per_class=MAX_PER_CLASS,
                model_path=MODEL_PATH, report_dir=None):
    """Train, evaluate, and save the TF-IDF sentiment baseline."""
    dataset_path = _find_dataset(dataset_path)
    raw_texts, labels = load_reviews(dataset_path, max_per_class)
    stop_words = _english_stop_words()
    texts = [clean_text(text, stop_words) for text in raw_texts]
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=SEED,
        stratify=labels,
    )

    vectorizer, classifier = fit_classical_baseline(x_train, y_train)
    test_features = vectorizer.transform(x_test)
    predictions = classifier.predict(test_features)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=list(LABELS),
        output_dict=True,
        zero_division=0,
    )

    report_dir = Path(report_dir) if report_dir else METRICS_PATH.parent
    model_path = Path(model_path)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "classifier": classifier,
            "labels": LABELS,
            "stop_words": list(stop_words),
        },
        model_path,
    )
    metrics_path = report_dir / "day12_review_metrics.csv"
    terms_path = report_dir / "day12_informative_terms.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "dataset", "train_reviews", "test_reviews", "accuracy",
            "negative_precision", "negative_recall",
            "positive_precision", "positive_recall",
        ])
        writer.writeheader()
        writer.writerow({
            "dataset": dataset_path.name,
            "train_reviews": len(y_train),
            "test_reviews": len(y_test),
            "accuracy": accuracy,
            "negative_precision": report["negative"]["precision"],
            "negative_recall": report["negative"]["recall"],
            "positive_precision": report["positive"]["precision"],
            "positive_recall": report["positive"]["recall"],
        })

    terms = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]
    negative_indices = sorted(range(len(terms)), key=coefficients.__getitem__)[:20]
    positive_indices = sorted(
        range(len(terms)), key=coefficients.__getitem__, reverse=True
    )[:20]
    with terms_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["sentiment", "term", "coefficient"]
        )
        writer.writeheader()
        for sentiment, indices in (
            ("positive", positive_indices),
            ("negative", negative_indices),
        ):
            for index in indices:
                writer.writerow({
                    "sentiment": sentiment,
                    "term": terms[index],
                    "coefficient": float(coefficients[index]),
                })

    print(f"Test accuracy: {accuracy:.3f}")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved informative terms: {terms_path}")
    return accuracy


def predict_reviews(reviews, model_path=None):
    """Use BERT for review sentiment; pass a Day 12 artifact to use TF-IDF."""
    if model_path is None:
        if __package__:
            from .day13_bert_text_intelligence import predict_sentiment
        else:
            from day13_bert_text_intelligence import predict_sentiment

        result = predict_sentiment(reviews)
        if isinstance(reviews, str):
            return {"sentiment": result["label"], "confidence": result["confidence"]}
        return [
            {"sentiment": row["label"], "confidence": row["confidence"]}
            for row in result
        ]

    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Train the Day 12 model first: {model_path}")
    artifact = joblib.load(model_path)
    stop_words = set(artifact["stop_words"])
    single_review = isinstance(reviews, str)
    reviews = [reviews] if single_review else list(reviews)
    cleaned = [clean_text(review, stop_words) for review in reviews]
    features = artifact["vectorizer"].transform(cleaned)
    probabilities = artifact["classifier"].predict_proba(features)
    predictions = artifact["classifier"].classes_[probabilities.argmax(axis=1)]
    results = [
        {
            "sentiment": artifact["labels"][int(label)],
            "confidence": float(probability.max()),
        }
        for label, probability in zip(predictions, probabilities)
    ]
    return results[0] if single_review else results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Path to the Amazon review CSV")
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=MAX_PER_CLASS,
        help=f"Maximum reviews per sentiment class (default: {MAX_PER_CLASS})",
    )
    args = parser.parse_args()
    if args.max_per_class < 3:
        parser.error("--max-per-class must be at least 3")
    train_model(args.data, args.max_per_class)


if __name__ == "__main__":
    main()
