"""Create and validate a manual-response collection template."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from llm_project.dataset import get_questions
from llm_project.prompts import Condition, build_prompt

FIELDNAMES = [
    "question_id",
    "question",
    "gold_answer",
    "condition",
    "repetition",
    "model_name",
    "collection_date",
    "prompt",
    "response",
    "predicted_answer",
    "is_correct",
    "is_abstention",
    "annotator_notes",
]


def create_template(output_path: str | Path, repetitions: int = 3) -> Path:
    """Create one CSV row per question, condition and repetition.

    Fill in model_name, collection_date, response, predicted_answer,
    is_correct and is_abstention after querying the model manually.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()

        for question in get_questions():
            for condition in Condition:
                for repetition in range(1, repetitions + 1):
                    writer.writerow({
                        "question_id": question.question_id,
                        "question": question.question,
                        "gold_answer": question.gold_answer,
                        "condition": condition.value,
                        "repetition": repetition,
                        "model_name": "",
                        "collection_date": "",
                        "prompt": build_prompt(question.question, condition),
                        "response": "",
                        "predicted_answer": "",
                        "is_correct": "",
                        "is_abstention": "",
                        "annotator_notes": "",
                    })

    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the experiment response CSV template.")
    parser.add_argument("--output", default="data/responses.csv", help="Output CSV path.")
    parser.add_argument("--repetitions", type=int, default=3, help="Repeats per question and condition.")
    args = parser.parse_args()
    path = create_template(args.output, args.repetitions)
    print(f"Template created: {path.resolve()}")
    print("Complete the annotation columns before running the analysis.")


if __name__ == "__main__":
    main()
