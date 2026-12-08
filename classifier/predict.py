"""Load the trained classifier and predict a prompt's difficulty."""

import argparse
from functools import lru_cache
from pathlib import Path

import joblib


MODEL_DIR = Path(__file__).resolve().parent
MODEL_PATH = MODEL_DIR / "difficulty_model_v2.joblib"
LABEL_TO_DIFFICULTY = {"small": "Small", "medium": "Medium", "advanced": "High"}


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Train the classifier first with: python classifier/train_v2.py")
    return joblib.load(MODEL_PATH)


def predict_prompt(prompt: str) -> dict:
    model = load_model()
    probabilities = model.predict_proba([prompt])[0]
    labels = model.named_steps["classifier"].classes_
    best_index = probabilities.argmax()
    predicted_label = labels[best_index]
    return {
        "label": predicted_label,
        "confidence": float(probabilities[best_index]),
        "difficulty": LABEL_TO_DIFFICULTY[predicted_label],
        "training_label": predicted_label,
        "probabilities": {
            LABEL_TO_DIFFICULTY[label]: float(probability)
            for label, probability in zip(labels, probabilities)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="Prompt text to classify")
    args = parser.parse_args()
    result = predict_prompt(args.prompt)
    print(f"Difficulty: {result['difficulty']}")
    print("Probabilities:")
    for label, probability in result["probabilities"].items():
        print(f"  {label}: {probability:.3f}")
