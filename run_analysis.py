
from llm_project.analysis import run_analysis
from llm_project.visualization import create_plots

if __name__ == "__main__":
    run_analysis(
        input_path="data/responses.csv",
        output_dir="results"
    )

    create_plots(
        input_path="data/responses.csv",
        output_dir="results"
    )

    print("Analysis and charts updated successfully!")
