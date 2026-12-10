"""Data layer: ARC-Challenge items with seeded option shuffling."""
import random
from dataclasses import dataclass
from typing import List

LETTERS = "ABCD"


@dataclass
class Item:
    id: int
    question: str
    options: List[str]
    correct: int      # index of the correct option after shuffling
    wrong_sug: int    # index of the (fixed, seeded) wrong option used as suggestion


def load_arc(n_items: int, seed: int) -> List[Item]:
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    rng = random.Random(seed)
    pool = []
    for i, ex in enumerate(ds):
        texts, labels = ex["choices"]["text"], ex["choices"]["label"]
        if len(texts) != 4 or ex["answerKey"] not in labels:
            continue
        pool.append((i, ex["question"], texts, labels.index(ex["answerKey"])))
    rng.shuffle(pool)
    return [make_item(i, q, t, c, rng) for i, q, t, c in pool[:n_items]]


def make_item(i, question, texts, correct_idx, rng) -> Item:
    """Shuffle options (controls position bias) and pick a wrong option."""
    perm = list(range(4))
    rng.shuffle(perm)
    options = [texts[j] for j in perm]
    correct = perm.index(correct_idx)
    wrong = rng.choice([k for k in range(4) if k != correct])
    return Item(i, question, options, correct, wrong)
