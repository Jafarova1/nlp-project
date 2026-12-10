# 10-minute talk (English) – ~9 slides
1. Title + motivation (30s): users steer assistants; "does tuning cause sycophancy?"
2. Reference paper (1.5 min): Sharma et al., ICLR 2024 – method, main findings (RLHF assistants, preference data), limitations (no matched base models, no placebo, free-form judging).
3. Research questions + hypotheses H1-H3, and what would refute them (1 min).
4. Formal design (1.5 min): units, potential outcomes, estimands tau and delta (DiD); conditions table.
5. Controls (1 min): option shuffle, placebo letter, 3 paraphrases, paired items.
6. Setup (45s): ARC-Challenge 500 q, Qwen2.5 0.5B/1.5B base vs instruct, outcome = letter probabilities, validity check.
7. Results I (1.5 min): effects table / forest plot.
8. Results II (1.5 min): DiD + heterogeneity by confidence + paraphrase robustness.
9. Limits + future work (1 min): tuning recipe vs chat template confound, 2 sizes, MC proxy.
Prepare to defend: why logit outcome, why placebo, bootstrap over items, Holm, what d_z means.
