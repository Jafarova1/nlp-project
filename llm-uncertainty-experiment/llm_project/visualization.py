"""Create publication-friendly plots from experiment outputs."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def create_plots(results_dir: str | Path = "results") -> list[Path]:
    """Create accuracy/abstention and consistency plots.

    Expects ``condition_summary.csv`` produced by ``analysis.py``.
    """
    directory = Path(results_dir)
    summary_path = directory / "condition_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"{summary_path} not found. Run the analysis before plotting."
        )

    summary = pd.read_csv(summary_path)
    required = {
        "condition", "accuracy", "abstention_rate",
        "mean_within_question_agreement",
    }
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(f"Summary is missing columns: {sorted(missing)}")

    directory.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    metrics = [
        ("accuracy", "Factual accuracy", "accuracy_comparison.png"),
        ("abstention_rate", "Abstention rate", "abstention_comparison.png"),
        ("mean_within_question_agreement", "Within-question answer agreement", "consistency_comparison.png"),
    ]

    for metric, title, filename in metrics:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(summary["condition"], summary[metric])
        ax.set_title(title)
        ax.set_ylabel("Proportion")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Experimental condition")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        destination = directory / filename
        fig.savefig(destination, dpi=300, bbox_inches="tight")
        plt.close(fig)
        outputs.append(destination)

    print("Plots saved:")
    for path in outputs:
        print(f" - {path}")
    return outputs


if __name__ == "__main__":
    create_plots()
