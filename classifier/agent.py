"""Label prompts and append valid labels for future classifier training."""

import argparse
import csv
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel




FOLDER = Path(__file__).resolve().parent
PROJECT_ROOT = FOLDER.parent
PROMPT_FILE = FOLDER / "labeler_prompt.txt"
OUT_FILE = FOLDER / "llm_labeled.csv"
VALID_LABELS = {"small", "medium", "advanced"}

load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY was not found in the project .env or environment.")

model = os.getenv("OPENAI_AGENT_MODEL") or os.getenv("OPENAI_MODEL")
if not model:
    raise RuntimeError("Set OPENAI_AGENT_MODEL or OPENAI_MODEL in the project .env.")

client = OpenAI(api_key=api_key)
SYSTEM_PROMPT = PROMPT_FILE.read_text(encoding="utf-8")
SINGLE_QUERY_SYSTEM_PROMPT = SYSTEM_PROMPT.split("\nOUTPUT\n", 1)[0]
SINGLE_QUERY_SYSTEM_PROMPT = SINGLE_QUERY_SYSTEM_PROMPT.replace(
    "The user sends one combined input containing exactly three subqueries. Extract\n"
    "those three subqueries as separate, self-contained queries. If the input uses\n"
    "numbered query boundaries, each numbered item is one query: do not split or\n"
    "merge those items. For each, decide the cheapest model tier that would answer\n"
    "it correctly and well. You do NOT answer any query. You only label them.",
    "The user sends one prompt. Treat the entire prompt as one query; do not split\n"
    "it into multiple queries. Decide its cheapest sufficient model tier. Do not\n"
    "answer the prompt; only label it.",
).replace(
    "7. Preserve the meaning of each subquery. Do not invent, merge, omit, or answer\n"
    "   subqueries. Return exactly three labeled query objects.",
    "7. Preserve the meaning of the entire prompt. Do not invent, omit, or answer\n"
    "   any part of it.",
)
SINGLE_QUERY_SYSTEM_PROMPT += (
    "\n\nOUTPUT\nReturn only one structured object with fields `query` and `ans`. "
    "The `ans` value must be exactly `small`, `medium`, or `advanced`."
)


class LabeledQuery(BaseModel):
    query: str
    ans: str


class ThreeLabeledQueries(BaseModel):
    response_1: LabeledQuery
    response_2: LabeledQuery
    response_3: LabeledQuery


def label_single_query(query: str) -> str | None:
    """Label one router fallback prompt without saving invalid output."""
    response = client.chat.completions.parse(
        model=model,
        temperature=0,
        response_format=LabeledQuery,
        messages=[
            {"role": "system", "content": SINGLE_QUERY_SYSTEM_PROMPT},
            {"role": "user", "content": f"Prompt:\n{query}"},
        ],
    )
    result = response.choices[0].message.parsed
    if result is None or result.ans not in VALID_LABELS:
        return None
    return result.ans


def append_labeled_query(query: str, label: str) -> None:
    """Append a valid router fallback label in the classifier training format."""
    if label not in VALID_LABELS:
        raise ValueError("Only valid small, medium, or advanced labels can be saved.")
    new_file = not OUT_FILE.exists() or OUT_FILE.stat().st_size == 0
    with OUT_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(["prompt", "label"])
        writer.writerow([query, label])


def label_and_store(query: str) -> list[LabeledQuery] | None:
    """Label three subqueries with one API call; append nothing unless all are valid."""
    response = client.chat.completions.parse(
        model=model,
        temperature=0,
        response_format=ThreeLabeledQueries,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Combined query:\n{query}"},
        ],
    )

    batch = response.choices[0].message.parsed
    if batch is None:
        return None
    labeled_queries = [batch.response_1, batch.response_2, batch.response_3]
    if any(
        not item.query.strip() or item.ans not in VALID_LABELS
        for item in labeled_queries
    ):
        return None

    new_file = not OUT_FILE.exists() or OUT_FILE.stat().st_size == 0
    with OUT_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(["prompt", "label"])
        writer.writerows((item.query.strip(), item.ans) for item in labeled_queries)
    return labeled_queries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="Combined input containing three subqueries")
    args = parser.parse_args()
    result = label_and_store(args.prompt)
    if result is None:
        print("Invalid or incomplete model output; nothing was saved.")
    else:
        for item in result:
            print(f"{item.ans}: {item.query}")
        print(f"Appended {len(result)} rows to {OUT_FILE.name}.")
