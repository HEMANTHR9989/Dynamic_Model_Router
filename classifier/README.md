# Classifier and routing support

The final local classifier is the Logistic Regression pipeline in
`difficulty_model_v2.joblib`. It uses word and character TF-IDF features.
Training data columns `id`, `category`, `split`, and `source` are not model
features.

## Retain these datasets

- `train_v2.csv`: base training data.
- `test_v2.csv`: held-out test data used by evaluation and threshold sweep.
- `realistic_check_v2.csv`: separate realistic-prompt evaluation data.

These three v2 datasets are used by `train_v2.py` and `threshold_sweep.py`, so
keep them with the repository. Older v1 datasets and the v1 model are no longer
used by the app.

## Retrain the existing model

From the project root:

```powershell
python classifier/train_v2.py
```

The script combines `train_v2.csv` with valid, unique records from the local
`llm_labeled.csv` if present. It excludes duplicates and any prompts matching
the test or realistic-check sets. It overwrites `difficulty_model_v2.joblib`
and `metrics_v2.json` in place.

## Review the confidence threshold

```powershell
python classifier/threshold_sweep.py
```

The script writes `threshold_sweep.csv` and `threshold_sweep.json`. The selected
threshold is stored in the root `.env` as `ROUTER_CONFIDENCE_THRESHOLD`.

## Collect labels

`agent.py` has a three-query batch command and a one-query function for router
fallbacks. The Streamlit app saves only valid labels from low-confidence cases
to `llm_labeled.csv`; that file is ignored by Git because it may contain
user-provided prompts.

For a separate CSV of unlabeled prompts, use:

```powershell
python classifier/batch_label_unlabelled.py --input path\to\queries.csv --workers 8
```

The input CSV needs a `prompt` column. Completed batch labels append to
`llm_labeled.csv`; resumable token usage is written under `classifier/runs/`.
