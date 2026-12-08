"""Sweep confidence cutoffs on the held-out v2 test set."""

import csv
import json
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "difficulty_model_v2.joblib"
TEST_FILE = ROOT / "test_v2.csv"
SWEEP_FILE = ROOT / "threshold_sweep.csv"
RESULT_FILE = ROOT / "threshold_sweep.json"


def main() -> None:
    with TEST_FILE.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    model = joblib.load(MODEL_FILE)
    prompts = [row["prompt"] for row in rows]
    expected = np.asarray([row["label"] for row in rows])
    probabilities = model.predict_proba(prompts)
    predictions = model.classes_[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)

    sweep = []
    selected_threshold = None
    selected = None
    for threshold in np.arange(0.50, 1.00, 0.01):
        threshold = round(float(threshold), 2)
        accepted = confidence >= threshold
        accepted_count = int(accepted.sum())
        correct_count = int((predictions[accepted] == expected[accepted]).sum())
        accuracy = correct_count / accepted_count if accepted_count else None
        item = {
            "threshold": threshold,
            "accepted_count": accepted_count,
            "fallback_count": len(rows) - accepted_count,
            "classifier_coverage": accepted_count / len(rows),
            "accepted_accuracy": accuracy,
        }
        sweep.append(item)
        if selected is None and accepted_count and correct_count == accepted_count:
            selected_threshold = threshold
            selected = item

    with SWEEP_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=sweep[0].keys())
        writer.writeheader()
        writer.writerows(sweep)

    result = {
        "model": MODEL_FILE.name,
        "test_file": TEST_FILE.name,
        "test_examples": len(rows),
        "selection_rule": (
            "Choose the lowest swept threshold with zero classifier errors among "
            "accepted predictions, maximizing classifier coverage under that rule."
        ),
        "selected_threshold": selected_threshold,
        "selected_metrics": selected,
        "sweep_file": SWEEP_FILE.name,
        "note": "Threshold selected on this test set; use a fresh holdout for an unbiased final evaluation.",
    }
    RESULT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
