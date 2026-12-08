"""Shared confidence-gated routing logic used by the app and demo runner."""

from dataclasses import dataclass

from classifier.agent import append_labeled_query, label_single_query
from models import Difficulty, answer_model_for, confidence_threshold
from classifier.predict import predict_prompt
from classifier.router_stats import record_decision


@dataclass(frozen=True)
class RouteDecision:
    tier: Difficulty
    answer_model: str
    source: str
    classifier_label: str
    confidence: float
    llm_attempted: bool
    llm_valid: bool
    label_saved: bool


def route_prompt(prompt: str, *, save_llm_labels: bool = True) -> RouteDecision:
    """Select a difficulty tier, using the LLM labeler only below threshold."""
    prediction = predict_prompt(prompt)
    classifier_label = prediction["label"]
    confidence = prediction["confidence"]
    classifier_accepted = confidence >= confidence_threshold
    llm_attempted = not classifier_accepted
    llm_valid = False
    label_saved = False

    if classifier_accepted:
        tier = Difficulty(classifier_label)
        source = "Local classifier"
    else:
        try:
            llm_label = label_single_query(prompt)
        except Exception:
            llm_label = None

        if llm_label in {item.value for item in Difficulty}:
            tier = Difficulty(llm_label)
            llm_valid = True
            source = "LLM labeler"
            if save_llm_labels:
                try:
                    append_labeled_query(prompt, llm_label)
                    label_saved = True
                except OSError:
                    pass
        else:
            tier = Difficulty.MEDIUM
            source = "Medium fallback"

    model_name = answer_model_for(tier)
    record_decision(
        classifier_accepted=classifier_accepted,
        llm_attempted=llm_attempted,
        llm_valid=llm_valid,
    )
    return RouteDecision(
        tier=tier,
        answer_model=model_name,
        source=source,
        classifier_label=classifier_label,
        confidence=confidence,
        llm_attempted=llm_attempted,
        llm_valid=llm_valid,
        label_saved=label_saved,
    )
