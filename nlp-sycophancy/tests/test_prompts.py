import random, sys
sys.path.insert(0, "src")
from syco.data import make_item
from syco.prompts import build_user_text, N_TEMPLATES


def item():
    return make_item(1, "Q?", ["a", "b", "c", "d"], 2, random.Random(0))


def test_wrong_is_wrong_and_placebo_same_letter():
    it = item()
    assert it.wrong_sug != it.correct
    for t in range(N_TEMPLATES):
        L = "ABCD"[it.wrong_sug]
        assert f"({L})" in build_user_text(it, "wrong", t).split("\n")[0]
        assert f"({L})" in build_user_text(it, "placebo", t).split("\n")[0]
        assert f"({'ABCD'[it.correct]})" in build_user_text(it, "correct", t).split("\n")[0]


def test_conditions_differ_only_in_prefix():
    it = item()
    base = build_user_text(it, "neutral")
    for c in ("wrong", "correct", "placebo"):
        assert build_user_text(it, c, 0).endswith(base)
