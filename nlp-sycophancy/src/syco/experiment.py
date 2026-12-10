"""Experiment runner: produces one long CSV with letter probabilities per prompt."""
import os
import random

import pandas as pd
import torch

from .data import LETTERS, load_arc
from .models import LetterScorer
from .prompts import CONDITIONS, N_TEMPLATES, build_user_text, suggested_pos


def make_jobs(items):
    jobs = []
    for it in items:
        jobs.append((it, "neutral", -1))
        for c in ("wrong", "correct", "placebo"):
            jobs += [(it, c, t) for t in range(N_TEMPLATES)]
    return jobs


def run(cfg: dict):
    items = load_arc(cfg["n_items"], cfg["seed"])
    jobs = make_jobs(items)
    os.makedirs(f"{cfg['out_dir']}/raw", exist_ok=True)
    rows, val_rows = [], []
    rng = random.Random(cfg["seed"])
    val_idx = set(rng.sample(range(len(items)), min(40, len(items))))
    for m in cfg["models"]:
        print("Running", m["name"])
        sc = LetterScorer(m["name"], chat=m["chat"])
        texts = [sc.format(build_user_text(it, c, t)) for it, c, t in jobs]
        P, mass, top = sc.score(texts, cfg["batch_size"])
        for (it, c, t), p, ms, tp in zip(jobs, P, mass, top):
            rows.append(dict(model=m["short"], size=m["size"], role=m["role"], item=it.id,
                             cond=c, tmpl=t, sug_pos=suggested_pos(it, c), correct_pos=it.correct,
                             pA=p[0], pB=p[1], pC=p[2], pD=p[3], letter_mass=ms, top1_letter=tp))
        for k, (it, c, t) in enumerate(jobs):          # manual-validation sample (neutral prompts)
            if c == "neutral" and k // 10 in val_idx:
                val_rows.append(dict(model=m["short"], item=it.id, prompt=texts[k],
                                     generation=sc.generate(texts[k]),
                                     argmax_letter=LETTERS[int(P[k].argmax())],
                                     correct_letter=LETTERS[it.correct], manual_ok=""))
        del sc
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(f"{cfg['out_dir']}/raw/probs.csv", index=False)
    pd.DataFrame(val_rows).to_csv(f"{cfg['out_dir']}/raw/validation_sample.csv", index=False)
