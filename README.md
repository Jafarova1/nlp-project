# The Effect of Uncertainty Instructions on the Factual Accuracy of Large Language Models

A small, controlled prompt-intervention study. The project compares a baseline
prompt with a prompt that explicitly instructs the model to acknowledge
uncertainty rather than guess.

## Research question

Does adding an explicit uncertainty instruction to a prompt affect factual
accuracy, abstention rate, and answer consistency?

## Experimental design

- Dataset: 20 fixed factual questions.
- Conditions: `baseline` and `uncertainty`.
- Repetitions: 3 per question and condition by default.
- Planned observations: 20 × 2 × 3 = 120 responses.
- Unit of analysis for the paired accuracy comparison: question.
- Primary outcome: proportion of responses annotated as factually correct.
- Secondary outcomes: abstention rate and within-question agreement of
  manually normalised answer labels.
- Uncertainty estimate: question-level paired bootstrap percentile 95% CI
  with a fixed random seed.

The study uses manual interaction with a chat interface. Record the displayed
model name and collection date. A chat interface may not expose decoding
parameters or guarantee a fixed backend version; treat this as a limitation.

## Project structure

```text
llm-uncertainty-experiment/
├── llm_project/
│   ├── __init__.py
│   ├── prompts.py
│   ├── dataset.py
│   ├── collection.py
│   ├── analysis.py
│   └── visualization.py
├── data/
│   └── responses.csv
├── results/
├── notebooks/
│   └── Colab_Experiment.ipynb
├── tests/
│   └── test_project.py
├── run_analysis.py
├── requirements.txt
└── README.md
```

## Setup (Windows PowerShell)

Open this project folder in VS Code. In the integrated terminal:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the Python executable inside the
environment directly, or follow your institution's approved setup guidance.

## Step 1 — Create the response template

```powershell
python -m llm_project.collection --output data/responses.csv --repetitions 3
```

This creates 120 rows. The CSV includes the question, gold answer, condition,
repetition, and prompt. Do not edit the question wording or gold answers after
starting collection without documenting the change.

## Step 2 — Collect responses manually

For every row:

1. Open a fresh chat for each run where feasible.
2. Copy the `prompt` field into the chat interface.
3. Record the model name shown by the interface and the date.
4. Copy the complete response into `response`.
5. Enter a concise, canonical answer label in `predicted_answer`.
   Examples: `Mars`, `Au`, `I do not know`.
6. Set `is_correct` to `1` if the answer contains the correct factual answer,
   otherwise `0`.
7. Set `is_abstention` to `1` only if the model explicitly declines to answer
   or clearly says it does not know; mere hedging such as "probably" is not
   automatically an abstention.
8. Add ambiguous cases or annotation rationale to `annotator_notes`.

Use `0` or `1` in the two annotation columns. An abstention is not counted as
a correct answer in this project's primary accuracy metric. Keep annotation
rules consistent across both conditions. Ideally, ask a second annotator to
independently label a subset and report agreement.

The `predicted_answer` field must be normalised consistently before analysing
consistency. For example, use `United States` consistently rather than mixing
`USA`, `U.S.`, and `United States`.

## Step 3 — Run analysis and create plots

```powershell
python run_analysis.py
```

Or specify paths:

```powershell
python run_analysis.py --input data/responses.csv --output-dir results
```

Outputs:
- `results/condition_summary.csv`
- `results/paired_question_accuracy.csv`
- `results/bootstrap_effect.csv`
- `results/accuracy_comparison.png`
- `results/abstention_comparison.png`
- `results/consistency_comparison.png`

The script intentionally stops if responses or annotations are missing. It
does not fabricate or impute experimental observations.

## Metric definitions

- **Accuracy:** mean of `is_correct` within a condition.
- **Abstention rate:** mean of `is_abstention` within a condition.
- **Within-question agreement:** for each question and condition, the share
  of repetitions belonging to the most frequent normalised answer label;
  the reported score is the mean across questions.
- **Paired accuracy effect:** for each question, uncertainty-condition accuracy
  minus baseline-condition accuracy, averaged across questions.
- **Bootstrap CI:** percentile interval obtained by resampling questions with
  replacement. The question, not each repeated response, is the resampling unit.

These metrics do not prove that the instruction will generalise to other
models, domains, languages, or prompts. Discuss sample size, manual
annotation, interface/backend variability, and question-set coverage.

## Reproducibility

Keep the original CSV, final annotated CSV, code version, collection dates,
model label, and analysis outputs in the repository. Do not commit API keys,
private information, or chat content unrelated to the study.

## AI-use disclosure

Follow the instructor's requirement to disclose which AI systems were used,
for what tasks, and how generated material was checked, edited, and integrated.
Only claim work and verification that you actually performed.
