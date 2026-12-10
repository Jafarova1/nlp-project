
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASELINE_COLOR = "#355C7D"
UNCERTAINTY_COLOR = "#E08E45"

CONDITION_COLORS = {
    "baseline": BASELINE_COLOR,
    "uncertainty": UNCERTAINTY_COLOR,
}

CONDITION_ORDER = ["baseline", "uncertainty"]
DIFFICULTY_ORDER = ["Easy", "Medium", "Hard"]


# =========================================================
# 2. PROFESSIONAL CHART STYLE
# =========================================================

def set_chart_style():
    """Apply a consistent academic style to all figures."""

    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.bbox": "tight",
    })


def format_percent_axis(ax):
    """Format the y-axis as percentages."""

    ax.set_ylim(0, 1.10)
    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1, decimals=0)
    )


def add_bar_labels(ax, bars):
    """Display percentage labels above each bar."""

    for bar in bars:
        height = bar.get_height()

        if pd.isna(height):
            continue

        ax.annotate(
            f"{height:.0%}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                height
            ),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )


def save_chart(fig, output_path):
    """Save and close a figure."""

    fig.savefig(
        output_path,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.close(fig)


# =========================================================
# 3. LOAD AND VALIDATE DATA
# =========================================================

def prepare_data(input_path):
    """Load experimental responses and validate the dataset."""

    data = pd.read_csv(input_path)

    required_columns = {
        "question_id",
        "difficulty",
        "condition",
        "is_correct",
        "is_abstention",
        "predicted_answer",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    data["condition"] = (
        data["condition"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    data["difficulty"] = (
        data["difficulty"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    if not set(data["condition"]).issubset(CONDITION_ORDER):
        raise ValueError(
            "Condition values must be 'baseline' or 'uncertainty'."
        )

    if not set(data["difficulty"]).issubset(DIFFICULTY_ORDER):
        raise ValueError(
            "Difficulty values must be Easy, Medium or Hard."
        )

    data["is_correct"] = pd.to_numeric(
        data["is_correct"],
        errors="raise"
    )

    data["is_abstention"] = pd.to_numeric(
        data["is_abstention"],
        errors="raise"
    )

    if data[["is_correct", "is_abstention"]].isna().any().any():
        raise ValueError(
            "Some responses have not been evaluated."
        )

    if not data["is_correct"].isin([0, 1]).all():
        raise ValueError(
            "is_correct must contain only 0 or 1."
        )

    if not data["is_abstention"].isin([0, 1]).all():
        raise ValueError(
            "is_abstention must contain only 0 or 1."
        )

    return data


# =========================================================
# 4. CALCULATE METRICS
# =========================================================

def calculate_summary(data):
    """
    Calculate accuracy, abstention rate and answer consistency
    for each difficulty level and prompt condition.
    """

    summary = (
        data.groupby(
            ["difficulty", "condition"],
            as_index=False
        )
        .agg(
            accuracy=("is_correct", "mean"),
            abstention_rate=("is_abstention", "mean"),
            total_responses=("question_id", "count"),
        )
    )

    # Calculate consistency across repeated answers
    # for each question and prompt condition.

    valid = data.copy()

    valid["predicted_answer"] = (
        valid["predicted_answer"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    valid = valid[
        valid["predicted_answer"] != ""
    ]

    question_consistency = (
        valid.groupby(
            ["question_id", "difficulty", "condition"]
        )["predicted_answer"]
        .agg(
            lambda answers:
                answers.value_counts(normalize=True).max()
        )
        .reset_index(name="question_agreement")
    )

    consistency = (
        question_consistency.groupby(
            ["difficulty", "condition"],
            as_index=False
        )["question_agreement"]
        .mean()
        .rename(
            columns={
                "question_agreement": "consistency"
            }
        )
    )

    summary = summary.merge(
        consistency,
        on=["difficulty", "condition"],
        how="left",
    )

    return summary


# =========================================================
# 5. DIFFICULTY-LEVEL COMPARISON CHARTS
# =========================================================

def plot_by_difficulty(
    summary,
    metric,
    title,
    ylabel,
    filename,
    output_dir,
):
    """Create a professional grouped bar chart by difficulty."""

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(DIFFICULTY_ORDER))
    width = 0.32

    for index, condition in enumerate(CONDITION_ORDER):

        values = []

        for difficulty in DIFFICULTY_ORDER:

            row = summary[
                (summary["difficulty"] == difficulty)
                & (summary["condition"] == condition)
            ]

            if row.empty or pd.isna(row[metric].iloc[0]):
                values.append(np.nan)
            else:
                values.append(float(row[metric].iloc[0]))

        offset = (index - 0.5) * width

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=condition.capitalize(),
            color=CONDITION_COLORS[condition],
            edgecolor="white",
            linewidth=1.2,
            zorder=3,
        )

        add_bar_labels(ax, bars)

    ax.set_title(title, pad=20)
    ax.set_xlabel(
        "Question difficulty",
        labelpad=12
    )
    ax.set_ylabel(
        ylabel,
        labelpad=12
    )

    ax.set_xticks(x)
    ax.set_xticklabels(DIFFICULTY_ORDER)

    ax.legend(
        title="Prompt condition",
        loc="upper right",
    )

    format_percent_axis(ax)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25,
        zorder=0,
    )

    ax.grid(axis="x", visible=False)

    fig.tight_layout()

    save_chart(
        fig,
        output_dir / filename
    )


# =========================================================
# 6. OVERALL PERFORMANCE COMPARISON
# =========================================================

def plot_overall(data, output_dir):
    """
    Compare overall accuracy and answer consistency.
    Abstention is retained in the CSV summary but omitted
    from the visual comparison.
    """

    labels = [
        "Accuracy",
        "Consistency",
    ]

    overall_values = {}

    for condition in CONDITION_ORDER:

        subset = data[
            data["condition"] == condition
        ]

        accuracy = subset["is_correct"].mean()

        valid = subset.copy()

        valid["predicted_answer"] = (
            valid["predicted_answer"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        valid = valid[
            valid["predicted_answer"] != ""
        ]

        question_agreement = (
            valid.groupby("question_id")["predicted_answer"]
            .agg(
                lambda answers:
                    answers.value_counts(normalize=True).max()
            )
        )

        consistency = (
            question_agreement.mean()
            if not question_agreement.empty
            else np.nan
        )

        overall_values[condition] = [
            accuracy,
            consistency,
        ]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9, 6))

    bars1 = ax.bar(
        x - width / 2,
        overall_values["baseline"],
        width,
        label="Baseline",
        color=BASELINE_COLOR,
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
    )

    bars2 = ax.bar(
        x + width / 2,
        overall_values["uncertainty"],
        width,
        label="Uncertainty",
        color=UNCERTAINTY_COLOR,
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
    )

    add_bar_labels(ax, bars1)
    add_bar_labels(ax, bars2)

    ax.set_title(
        "Overall Performance Comparison",
        pad=20
    )

    ax.set_ylabel("Score", labelpad=12)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.legend(
        title="Prompt condition",
        loc="upper right",
    )

    format_percent_axis(ax)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25,
        zorder=0,
    )

    ax.grid(axis="x", visible=False)

    fig.tight_layout()

    save_chart(
        fig,
        output_dir / "overall_performance.png"
    )


# =========================================================
# 7. MAIN FUNCTION
# =========================================================

def create_plots(
    input_path="data/responses.csv",
    output_dir="results",
):
    """Generate the final academic visualization set."""

    set_chart_style()

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    data = prepare_data(input_path)

    summary = calculate_summary(data)

    # Save all calculated metrics, including abstention rate.
    summary.to_csv(
        output_dir / "visualization_summary.csv",
        index=False,
    )

    # Chart 1: Accuracy by difficulty
    plot_by_difficulty(
        summary=summary,
        metric="accuracy",
        title="Accuracy by Question Difficulty",
        ylabel="Accuracy",
        filename="accuracy_by_difficulty.png",
        output_dir=output_dir,
    )

    # Chart 2: Consistency by difficulty
    plot_by_difficulty(
        summary=summary,
        metric="consistency",
        title="Answer Consistency by Question Difficulty",
        ylabel="Consistency",
        filename="consistency_by_difficulty.png",
        output_dir=output_dir,
    )

    # Chart 3: Overall performance
    plot_overall(
        data=data,
        output_dir=output_dir,
    )

    print("\nVisualization completed successfully.")

    print("\nGenerated files:")

    print("- accuracy_by_difficulty.png")
    print("- consistency_by_difficulty.png")
    print("- overall_performance.png")
    print("- visualization_summary.csv")

    print(f"\nOutput directory: {output_dir.resolve()}")


# =========================================================
# 8. RUN
# =========================================================

if __name__ == "__main__":
    create_plots()
