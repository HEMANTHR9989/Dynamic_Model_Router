"""Refit the existing v2 classifier with accumulated LLM-labeled prompts."""

import json
from pathlib import Path

import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score

from pipeline import build_pipeline, evaluate, load_dataset


ROOT = Path(__file__).resolve().parent


def main() -> None:
    train_prompts, train_labels = load_dataset(ROOT / "train_v2.csv")
    test_prompts, test_labels = load_dataset(ROOT / "test_v2.csv")
    realistic_prompts, realistic_labels = load_dataset(ROOT / "realistic_check_v2.csv")
    llm_data_path = ROOT / "llm_labeled.csv"
    if llm_data_path.exists():
        llm_prompts, llm_labels = load_dataset(llm_data_path)
    else:
        llm_prompts, llm_labels = [], []

    # Keep both evaluation sets out of training, and avoid overweighting any
    # prompt already present in the original or newly labeled training data.
    evaluation_prompts = {
        prompt.strip().casefold()
        for prompt in test_prompts + realistic_prompts
    }
    seen_prompts = {prompt.strip().casefold() for prompt in train_prompts}
    llm_duplicates_skipped = 0
    llm_evaluation_overlap_skipped = 0
    llm_prompts_added = []
    llm_labels_added = []
    for prompt, label in zip(llm_prompts, llm_labels):
        normalized = prompt.strip().casefold()
        if normalized in evaluation_prompts:
            llm_evaluation_overlap_skipped += 1
        elif normalized in seen_prompts:
            llm_duplicates_skipped += 1
        else:
            seen_prompts.add(normalized)
            llm_prompts_added.append(prompt)
            llm_labels_added.append(label)

    training_prompts = train_prompts + llm_prompts_added
    training_labels = train_labels + llm_labels_added

    previous_metrics_path = ROOT / "metrics_v2.json"
    baseline = {}
    if previous_metrics_path.exists():
        previous_metrics = json.loads(previous_metrics_path.read_text(encoding="utf-8"))
        baseline = {
            split: {
                "accuracy": previous_metrics[split]["accuracy"],
                "macro_f1": previous_metrics[split]["macro_f1"],
            }
            for split in ("test", "realistic_check")
            if split in previous_metrics
        }

    cv_scores = cross_val_score(
        build_pipeline(),
        training_prompts,
        training_labels,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="f1_macro",
    )

    model = build_pipeline()
    model.fit(training_prompts, training_labels)

    results = {
        "version": 2,
        "training_examples": len(training_labels),
        "original_training_examples": len(train_labels),
        "llm_labeled_rows": len(llm_prompts),
        "llm_labeled_rows_added": len(llm_prompts_added),
        "llm_labeled_duplicates_skipped": llm_duplicates_skipped,
        "llm_labeled_evaluation_overlap_skipped": llm_evaluation_overlap_skipped,
        "previous_v2_metrics_before_refit": baseline,
        "cross_validation_macro_f1": {
            "fold_scores": cv_scores.tolist(),
            "mean": float(cv_scores.mean()),
            "standard_deviation": float(cv_scores.std()),
        },
        "test": evaluate(model, test_prompts, test_labels),
        "realistic_check": evaluate(model, realistic_prompts, realistic_labels),
        "features_used": ["prompt"],
        "ignored_columns": ["id", "category", "split", "source"],
        "label_mapping_for_router": {
            "small": "Small",
            "medium": "Medium",
            "advanced": "High",
        },
    }

    joblib.dump(model, ROOT / "difficulty_model_v2.joblib")
    (ROOT / "metrics_v2.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(
        f"Refit existing v2 model on {len(training_labels)} prompts "
        f"({len(train_labels)} original + {len(llm_prompts_added)} new labeled)."
    )
    print(
        f"Skipped {llm_duplicates_skipped} duplicate rows and "
        f"{llm_evaluation_overlap_skipped} rows overlapping evaluation data."
    )
    print(
        "5-fold CV macro F1: "
        f"{results['cross_validation_macro_f1']['mean']:.3f} "
        f"(+/- {results['cross_validation_macro_f1']['standard_deviation']:.3f})"
    )
    for split_name in ("test", "realistic_check"):
        split = results[split_name]
        print(
            f"{split_name}: accuracy={split['accuracy']:.3f}, "
            f"macro_f1={split['macro_f1']:.3f}, examples={split['examples']}"
        )
    print("Overwrote classifier/difficulty_model_v2.joblib and classifier/metrics_v2.json")


if __name__ == "__main__":
    main()
