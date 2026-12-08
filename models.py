"""Shared OpenAI answer client and tier-to-model routing configuration."""

import os
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv(Path(__file__).with_name(".env"))


def _required_setting(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Add it to the project's .env file or environment.")
    return value


class Difficulty(str, Enum):
    SMALL = "small"
    MEDIUM = "medium"
    ADVANCED = "advanced"


client = OpenAI(api_key=_required_setting("OPENAI_API_KEY"))

_ANSWER_MODELS = {
    Difficulty.SMALL: _required_setting("OPENAI_MODEL_SMALL"),
    Difficulty.MEDIUM: _required_setting("OPENAI_MODEL_MEDIUM"),
    Difficulty.ADVANCED: _required_setting("OPENAI_MODEL_HIGH"),
}

try:
    confidence_threshold = float(os.getenv("ROUTER_CONFIDENCE_THRESHOLD", "0.7"))
except ValueError as error:
    raise RuntimeError("ROUTER_CONFIDENCE_THRESHOLD must be a number from 0 to 1.") from error
if not 0 <= confidence_threshold <= 1:
    raise RuntimeError("ROUTER_CONFIDENCE_THRESHOLD must be a number from 0 to 1.")


def answer_model_for(difficulty: Difficulty | str) -> str:
    return _ANSWER_MODELS[Difficulty(difficulty)]


def generate_response(prompt: str, model_name: str) -> str:
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response.choices[0].message.content
    if answer is None:
        raise RuntimeError("The selected model did not return a text response.")
    return answer
