"""Shared text-classification pipeline and dataset helpers."""

import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline


LABELS = ("small", "medium", "advanced")


def load_dataset(path: Path) -> tuple[list[str], list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    required = {"prompt", "label"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path.name} must contain prompt and label columns")

    prompts = [row["prompt"].strip() for row in rows]
    labels = [row["label"].strip().lower() for row in rows]
    if any(not prompt for prompt in prompts):
        raise ValueError(f"{path.name} contains an empty prompt")
    unexpected = sorted(set(labels) - set(LABELS))
    if unexpected:
        raise ValueError(f"{path.name} contains unsupported labels: {unexpected}")
    return prompts, labels


def build_pipeline() -> Pipeline:
    text_features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            (
                "character",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", text_features),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )


def evaluate(model: Pipeline, prompts: list[str], labels: list[str]) -> dict:
    predictions = model.predict(prompts)
    return {
        "examples": len(labels),
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, labels=LABELS, average="macro", zero_division=0),
        "classification_report": classification_report(
            labels, predictions, labels=LABELS, output_dict=True, zero_division=0
        ),
        "confusion_matrix_labels": list(LABELS),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=LABELS).tolist(),
    }
