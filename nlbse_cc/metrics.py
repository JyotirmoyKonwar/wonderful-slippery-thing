"""Per-task F1, dev threshold tuning and the competition score."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .config import MAX_GFLOPS, MAX_RUNTIME, TASKS


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, np.float64)))


def best_thresholds(Y, P, grid=None):
    """Per task, the probability cut (0.02..0.98) with the best F1 on (Y, P). Use on dev only."""
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2) if grid is None else grid
    return [float(grid[int(np.argmax([f1_score(Y[:, j], P[:, j] >= t, zero_division=0) for t in grid]))])
            for j in range(Y.shape[1])]


def scores(Y, P, thr):
    res = {}
    for j, t in enumerate(TASKS):
        p = P[:, j] >= thr[j]
        res[t] = dict(accuracy=accuracy_score(Y[:, j], p), precision=precision_score(Y[:, j], p, zero_division=0),
                      recall=recall_score(Y[:, j], p, zero_division=0), f1=f1_score(Y[:, j], p, zero_division=0))
    res["Average"] = {k: float(np.mean([res[t][k] for t in TASKS])) for k in res[TASKS[0]]}
    return res


def score_table(res):
    import pandas as pd
    return pd.DataFrame(res).T[["accuracy", "precision", "recall", "f1"]].round(4)


def competition_score(f1, runtime_s, gflops):
    """0.6 x mean F1 + 0.2 x runtime term + 0.2 x GFLOPs term (NLBSE'27 tool competition)."""
    return (0.6 * f1 + 0.2 * max((MAX_RUNTIME - runtime_s) / MAX_RUNTIME, 0)
            + 0.2 * max((MAX_GFLOPS - gflops) / MAX_GFLOPS, 0))
