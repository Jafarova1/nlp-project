
import os
import pandas as pd


def load_responses(input_path):
    """Load and validate experimental response data."""

    data = pd.read_csv(input_path)

    required_columns = [
        "question_id",
        "difficulty",
        "condition",
        "repetition",
        "predicted_answer",
        "is_correct",
        "is_abstention",
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Normalize condition names
    data["condition"] = (
        data["condition"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    valid_conditions = {"baseline", "uncertainty"}
    invalid = set(data["condition"].unique()) - valid_conditions

    if invalid:
        raise ValueError(f"Invalid condition values: {sorted(invalid)}")

    # Normalize difficulty names
    data["difficulty"] = (
        data["difficulty"]
        .astype(str)
        .str.strip()
        .str.capitalize()
    )

    valid_difficulties = {"Easy", "Medium", "Hard"}
    invalid_difficulties = (
        set(data["difficulty"].unique()) - valid_difficulties
    )

    if invalid_difficulties:
        raise ValueError(
            f"Invalid difficulty values: {sorted(invalid_difficulties)}"
        )

    # Convert evaluation columns to numeric values
    for column in ["is_correct", "is_abstention"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[["is_correct", "is_abstention"]].isna().any().any():
        raise ValueError(
            "Some responses have not been evaluated. "
            "Fill in is_correct and is_abstention first."
        )

    for column in ["is_correct", "is_abstention"]:
        if not data[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain only 0 or 1.")

    if data["predicted_answer"].isna().any():
        raise ValueError("Some predicted_answer cells are empty.")

    data["predicted_answer"] = (
        data["predicted_answer"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if (data["predicted_answer"] == "").any():
        raise ValueError("Some predicted_answer cells are empty.")

    return data


def calculate_consistency(data):
    """
    Calculate consistency for each question and condition.

    Consistency is 1 if all repetitions have the same normalized
    predicted answer; otherwise it is 0.
    """

    question_consistency = (
        data.groupby(
            ["question_id", "difficulty", "condition"]
        )["predicted_answer"]
        .nunique()
        .reset_index(name="unique_answers")
    )

    question_consistency["consistency"] = (
        question_consistency["unique_answers"] == 1
    ).astype(float)

    return question_consistency


def run_analysis(
    input_path="data/responses.csv",
    output_dir="results"
):
    """Calculate overall and difficulty-level experiment metrics."""

    os.makedirs(output_dir, exist_ok=True)

    data = load_responses(input_path)

    # Overall accuracy and abstention
    overall = (
        data.groupby("condition")
        .agg(
            accuracy=("is_correct", "mean"),
            abstention_rate=("is_abstention", "mean"),
            total_responses=("question_id", "count"),
        )
        .reset_index()
    )

    # Calculate consistency by question
    consistency_data = calculate_consistency(data)

    overall_consistency = (
        consistency_data.groupby("condition")
        ["consistency"]
        .mean()
        .reset_index()
    )

    overall = overall.merge(
        overall_consistency,
        on="condition",
        how="left"
    )

    # Metrics by difficulty
    difficulty_summary = (
        data.groupby(["difficulty", "condition"])
        .agg(
            accuracy=("is_correct", "mean"),
            abstention_rate=("is_abstention", "mean"),
            total_responses=("question_id", "count"),
        )
        .reset_index()
    )

    difficulty_consistency = (
        consistency_data.groupby(["difficulty", "condition"])
        ["consistency"]
        .mean()
        .reset_index()
    )

    difficulty_summary = difficulty_summary.merge(
        difficulty_consistency,
        on=["difficulty", "condition"],
        how="left"
    )

    # Keep difficulty levels in the correct order
    difficulty_order = ["Easy", "Medium", "Hard"]

    difficulty_summary["difficulty"] = pd.Categorical(
        difficulty_summary["difficulty"],
        categories=difficulty_order,
        ordered=True
    )

    difficulty_summary = difficulty_summary.sort_values(
        ["difficulty", "condition"]
    )

    # Save results
    overall.to_csv(
        os.path.join(output_dir, "condition_summary.csv"),
        index=False
    )

    difficulty_summary.to_csv(
        os.path.join(output_dir, "difficulty_summary.csv"),
        index=False
    )

    consistency_data.to_csv(
        os.path.join(output_dir, "question_consistency.csv"),
        index=False
    )

    print("\n========== OVERALL RESULTS ==========")
    print(overall.to_string(index=False))

    print("\n========== RESULTS BY DIFFICULTY ==========")
    print(difficulty_summary.to_string(index=False))

    print("\nResults saved in:", output_dir)

    return overall, difficulty_summary


if __name__ == "__main__":
    run_analysis()
