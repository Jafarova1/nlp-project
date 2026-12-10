"""Convenience entry point for the complete analysis workflow."""

import argparse

from llm_project.analysis import run_analysis
from llm_project.visualization import create_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM uncertainty experiment analysis.")
    parser.add_argument("--input", default="data/responses.csv")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    run_analysis(args.input, args.output_dir)
    create_plots(args.output_dir)


if __name__ == "__main__":
    main()
