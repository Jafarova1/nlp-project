"""Evaluation and paired uncertainty analysis for the collected responses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "question_id", "condition", "repetition", "model_name",
    "collection_date", "response", "predicted_answer",
    "is_correct", "is_abstention",
}


def load_responses(path: str | Path) -> pd.DataFrame:
    """Load responses and validate required fields and annotations."""
    data = pd.read_csv(path, keep_default_na=False)
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    if data.empty:
        raise ValueError("The response CSV is empty.")

    for column in ["question_id", "condition", "repetition"]:
        if (data[column].astype(str).str.strip() == "").any():
            raise ValueError(f"Column {column!r} contains blank values.")

    valid_conditions = {"baseline", "uncertainty"}
    invalid = set(data["condition"]) - valid_conditions
    if invalid:
        raise ValueError(f"Invalid condition values: {sorted(invalid)}")

    for column in ["is_correct", "is_abstention"]:
        values = data[column].astype(str).str.strip()
        if not values.isin({"0", "1"}).all():
            raise ValueError(
                f"Column {column!r} must contain only 0 or 1. "
                "Annotate every row before analysis."
            )
        data[column] = values.astype(int)

    for column in ["response", "predicted_answer", "model_name", "collection_date"]:
        blank_required = data[column].astype(str).str.strip().eq("")
        if blank_required.any():
            raise ValueError(
                f"{int(blank_required.sum())} row(s) have blank values in {column!r}. "
                "Complete the collection and annotation fields before analysis."
            )

    if (data["is_correct"] + data["is_abstention"] > 1).any():
        raise ValueError("A row cannot be both correct and an abstention.")

    data["repetition"] = pd.to_numeric(data["repetition"], errors="raise").astype(int)
    return data


def condition_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate accuracy, abstention and answer consistency by condition."""
    summary_rows = []
    for condition, group in data.groupby("condition"):
        # predicted_answer is a manually normalised answer label. Consistency
        # is exact agreement of these labels across repetitions per question.
        per_question_agreement = (
            group.assign(
                _label=group["predicted_answer"].astype(str).str.strip().str.casefold()
            )
            .groupby("question_id")["_label"]
            .agg(lambda values: values.value_counts().max() / len(values))
        )

        summary_rows.append({
            "condition": condition,
            "n_responses": len(group),
            "accuracy": group["is_correct"].mean(),
            "abstention_rate": group["is_abstention"].mean(),
            "mean_within_question_agreement": per_question_agreement.mean(),
            "n_questions": group["question_id"].nunique(),
        })

    return pd.DataFrame(summary_rows).sort_values("condition").reset_index(drop=True)


def paired_question_accuracy(data: pd.DataFrame) -> pd.DataFrame:
    """Return per-question accuracy difference: uncertainty minus baseline."""
    by_question = (
        data.groupby(["question_id", "condition"])["is_correct"]
        .mean()
        .unstack("condition")
    )
    if not {"baseline", "uncertainty"}.issubset(by_question.columns):
        raise ValueError("Both baseline and uncertainty conditions are required.")
    paired = by_question.dropna(subset=["baseline", "uncertainty"]).copy()
    paired["accuracy_difference"] = paired["uncertainty"] - paired["baseline"]
    return paired.reset_index()


def bootstrap_mean_ci(
    values: np.ndarray,
    confidence: float = 0.95,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Estimate mean and percentile bootstrap confidence interval."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        raise ValueError("No values available for bootstrap.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_bootstrap, values.size), replace=True)
    means = samples.mean(axis=1)
    alpha = 1 - confidence
    lower, upper = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), float(lower), float(upper)


def run_analysis(input_path: str | Path, output_dir: str | Path) -> dict[str, Path]:
    """Run summaries and save reproducible CSV outputs."""
    data = load_responses(input_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    summary = condition_summary(data)
    paired = paired_question_accuracy(data)
    mean, lower, upper = bootstrap_mean_ci(paired["accuracy_difference"].to_numpy())

    effect = pd.DataFrame([{
        "effect_definition": "uncertainty accuracy - baseline accuracy",
        "mean_paired_accuracy_difference": mean,
        "bootstrap_95ci_lower": lower,
        "bootstrap_95ci_upper": upper,
        "n_paired_questions": len(paired),
        "bootstrap_repetitions": 10000,
        "random_seed": 42,
    }])

    paths = {
        "summary": output / "condition_summary.csv",
        "paired": output / "paired_question_accuracy.csv",
        "effect": output / "bootstrap_effect.csv",
    }
    summary.to_csv(paths["summary"], index=False)
    paired.to_csv(paths["paired"], index=False)
    effect.to_csv(paths["effect"], index=False)

    print("\nCondition summary")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nPaired accuracy effect (uncertainty - baseline)")
    print(f"Mean difference: {mean:.3f}")
    print(f"95% bootstrap CI: [{lower:.3f}, {upper:.3f}]")
    print(f"Analysis files saved in: {output.resolve()}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse the prompt intervention experiment.")
    parser.add_argument("--input", default="data/responses.csv")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    run_analysis(args.input, args.output_dir)


if __name__ == "__main__":
    main()
