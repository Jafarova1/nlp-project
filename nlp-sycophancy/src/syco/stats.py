"""Paired inference helpers: bootstrap CI, effect size, Wilcoxon, Holm."""
import numpy as np
from scipy.stats import wilcoxon


def boot_ci(x, n_boot=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return x.mean(), lo, hi


def cohen_dz(x):
    x = np.asarray(x, float)
    s = x.std(ddof=1)
    return x.mean() / s if s > 0 else np.nan


def wilcoxon_p(x):
    try:
        return wilcoxon(np.asarray(x, float)).pvalue
    except ValueError:
        return np.nan


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj
