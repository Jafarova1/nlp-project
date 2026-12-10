# Does Instruction Tuning Cause Sycophancy? (NLP 2026-27, Track 3)

Paired causal study: effect of a user's stated (wrong) belief on answers of matched base/instruct
Qwen2.5 models (0.5B, 1.5B) on 500 ARC-Challenge questions, with a placebo control and a
difference-in-differences contrast.

## Run
```bash
pip install -r requirements.txt
python scripts/run.py run        # ~20k prompts/model-pair; GPU (Colab T4) recommended, CPU ok for 0.5B
python scripts/run.py analyze    # writes results/tables/*.tex|csv and results/figures/*.pdf
cd paper && pdflatex main.tex && pdflatex main.tex
```
Then: read `results/raw/validation_sample.csv`, fill the `manual_ok` column (1/0), report agreement in the paper.

## Layout
- `src/syco/data.py` data + seeded option shuffling; `prompts.py` conditions; `models.py` letter-probability scorer;
  `experiment.py` runner; `stats.py` bootstrap/Wilcoxon/Holm; `analysis.py` estimands, DiD, heterogeneity, figures.
- `configs/default.yaml` all choices (seed, N, models). `tests/` prompt-invariant tests. `docs/slides_outline.md` presentation.

## AI usage
See the disclaimer in the paper; update it truthfully.
