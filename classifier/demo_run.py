"""Run the published demo prompt set through the same router as the app."""

import csv
from pathlib import Path

from classifier.router import route_prompt
from models import generate_response


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_FILE = PROJECT_ROOT / "docs" / "demo-prompts.csv"
RESULTS_FILE = PROJECT_ROOT / "docs" / "demo-results.csv"


def main() -> None:
    with PROMPTS_FILE.open(newline="", encoding="utf-8-sig") as file:
        prompts = list(csv.DictReader(file))
    results = []
    total = len(prompts)
    correct = 0
    source_counts = {"Local classifier": 0, "LLM labeler": 0, "Medium fallback": 0}

    for index, item in enumerate(prompts, 1):
        prompt = item["prompt"].strip()
        expected = item["expected_tier"].strip()
        try:
            decision = route_prompt(prompt, save_llm_labels=False)
            generate_response(prompt, decision.answer_model)
            matched = decision.tier.value == expected
            correct += int(matched)
            source_counts[decision.source] += 1
            results.append(
                {
                    "prompt": prompt,
                    "expected_tier": expected,
                    "routed_tier": decision.tier.value,
                    "source": decision.source,
                    "confidence": f"{decision.confidence:.4f}",
                    "answer_model": decision.answer_model,
                    "match": matched,
                }
            )
            print(
                f"{index:02d}/{total}: {decision.tier.value} via {decision.source} "
                f"({decision.confidence:.2f}), {decision.answer_model}, "
                f"expected {expected}: {'match' if matched else 'different'}",
                flush=True,
            )
        except Exception as error:
            results.append(
                {
                    "prompt": prompt,
                    "expected_tier": expected,
                    "routed_tier": "error",
                    "source": "error",
                    "confidence": "",
                    "answer_model": "",
                    "match": False,
                }
            )
            print(f"{index:02d}/{total}: error ({type(error).__name__})", flush=True)

    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    completed = sum(row["routed_tier"] != "error" for row in results)
    print(f"Completed: {completed}/{total}")
    print(f"Tier match: {correct}/{total} ({correct / total:.1%})")
    print(f"Decision sources: {source_counts}")
    print(f"Results: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
