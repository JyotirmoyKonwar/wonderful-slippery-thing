"""Quick CPU probe: how far do cheap lexical and nearest-neighbour models get
compared with the CodeBERT baseline (mean F1 0.910)?

Models (each predicts both labels [weakness, MAT] from `Function` only):
  A. TF-IDF (code tokens + comment tokens + char n-grams) -> logistic regression per label
  B. kNN: cosine nearest neighbours over code-token TF-IDF, similarity-weighted vote
Also reports duplicate / near-duplicate overlap between train and public test.

Thresholds are tuned on a 10% dev split carved from train; the public test split
is scored once with those thresholds (and at 0.5 for reference).

Usage: python probes/lexical_knn_probe.py [--sample N]
"""

import argparse
import hashlib
import json
import re
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

TASKS = ["Vulnerability", "MAT"]
BASELINE = {"Vulnerability": 0.939, "MAT": 0.881, "Average": 0.910}
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
TOKEN_RE = r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|&&|\|\||[^\sA-Za-z0-9_]"


def comments(code: str) -> str:
    return " ".join(COMMENT_RE.findall(code))


def strip_ws(code: str) -> str:
    return re.sub(r"\s+", "", code)


def metrics(y, p):
    return dict(
        Accuracy=accuracy_score(y, p),
        Precision=precision_score(y, p, zero_division=0),
        Recall=recall_score(y, p, zero_division=0),
        F1=f1_score(y, p, zero_division=0),
    )


def best_threshold(y, prob):
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, prob >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def report(name, Y, P, thresholds):
    rows = {}
    for j, task in enumerate(TASKS):
        rows[task] = metrics(Y[:, j], P[:, j] >= thresholds[j])
    rows["Average"] = {k: float(np.mean([rows[t][k] for t in TASKS])) for k in rows[TASKS[0]]}
    print(f"\n=== {name} (thresholds {['%.2f' % t for t in thresholds]}) ===")
    print(f"{'':15s}{'Acc':>8s}{'Prec':>8s}{'Rec':>8s}{'F1':>8s}{'base F1':>9s}{'delta':>8s}")
    for task, m in rows.items():
        d = m["F1"] - BASELINE[task]
        print(f"{task:15s}{m['Accuracy']:8.3f}{m['Precision']:8.3f}{m['Recall']:8.3f}{m['F1']:8.3f}"
              f"{BASELINE[task]:9.3f}{d:+8.3f}")
    return rows


def knn_probs(Q, R, Yr, k, chunk=256):
    """Cosine kNN (rows are L2-normalised TF-IDF). Returns weighted-vote probs and top-1 sim."""
    probs = np.zeros((Q.shape[0], Yr.shape[1]), dtype=np.float32)
    top1 = np.zeros(Q.shape[0], dtype=np.float32)
    Rt = R.T.tocsr()
    for s in range(0, Q.shape[0], chunk):
        S = (Q[s:s + chunk] @ Rt).toarray()
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        sims = np.take_along_axis(S, idx, axis=1)
        w = np.maximum(sims, 1e-6) ** 4  # sharpen towards closest neighbours
        probs[s:s + chunk] = (w[:, :, None] * Yr[idx]).sum(1) / w.sum(1, keepdims=True)
        top1[s:s + chunk] = sims.max(1)
    return probs, top1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, help="subsample train for a fast dry run")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="probes/probe_results.json")
    args = ap.parse_args()

    t0 = time.time()
    ds = load_dataset("NLBSE/nlbse27-code-comment-classification")
    Xtr_all = list(ds["train"]["Function"])
    Ytr_all = np.array(ds["train"]["Label"], dtype=np.int8)
    Xte = list(ds["test"]["Function"])
    Yte = np.array(ds["test"]["Label"], dtype=np.int8)
    if args.sample:
        rng = np.random.default_rng(0)
        keep = rng.choice(len(Xtr_all), args.sample, replace=False)
        Xtr_all = [Xtr_all[i] for i in keep]
        Ytr_all = Ytr_all[keep]
    print(f"loaded train={len(Xtr_all)} test={len(Xte)} in {time.time() - t0:.0f}s")
    print("train joint labels:", Counter(map(tuple, Ytr_all.tolist())))
    print("test  joint labels:", Counter(map(tuple, Yte.tolist())))

    # ---------- data audit: duplicates and comment visibility ----------
    h = lambda s: hashlib.md5(strip_ws(s).encode()).hexdigest()
    tr_hash = {}
    for x, y in zip(Xtr_all, Ytr_all):
        tr_hash.setdefault(h(x), []).append(tuple(y))
    te_h = [h(x) for x in Xte]
    in_train = np.array([t in tr_hash for t in te_h])
    conflicts = sum(1 for v in tr_hash.values() if len(set(v)) > 1)
    print(f"\n[audit] exact (whitespace-insensitive) test functions also in train: "
          f"{in_train.mean():.1%}  ({in_train.sum()})")
    print(f"[audit] train hash groups with conflicting labels: {conflicts}")
    has_c = np.array([bool(COMMENT_RE.search(x)) for x in Xte])
    print(f"[audit] test functions with any comment: {has_c.mean():.1%}; "
          f"among MAT-positive: {has_c[Yte[:, 1] == 1].mean():.1%}")

    strat = [f"{a}{b}" for a, b in Ytr_all]
    idx_tr, idx_dev = train_test_split(np.arange(len(Xtr_all)), test_size=0.1,
                                       stratify=strat, random_state=0)
    Xtr = [Xtr_all[i] for i in idx_tr]; Ytr = Ytr_all[idx_tr]
    Xdev = [Xtr_all[i] for i in idx_dev]; Ydev = Ytr_all[idx_dev]

    # ---------- Model A: TF-IDF + logistic regression ----------
    t = time.time()
    code_vec = TfidfVectorizer(token_pattern=TOKEN_RE, lowercase=False, ngram_range=(1, 2),
                               min_df=3, max_features=400_000, sublinear_tf=True, dtype=np.float32)
    cmt_vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                              max_features=100_000, sublinear_tf=True, dtype=np.float32)
    chr_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                              max_features=300_000, sublinear_tf=True, dtype=np.float32)

    def feats(X, fit=False):
        C = [comments(x) for x in X]
        f = (lambda v, d: v.fit_transform(d)) if fit else (lambda v, d: v.transform(d))
        Xc = f(code_vec, X)
        return sp.hstack([Xc, f(cmt_vec, C), f(chr_vec, X)]).tocsr(), Xc

    Ftr, Ctr = feats(Xtr, fit=True)
    Fdev, Cdev = feats(Xdev)
    Fte, Cte = feats(Xte)
    print(f"\n[A] vectorised: {Ftr.shape[1]} features in {time.time() - t:.0f}s")

    t = time.time()
    clfs = [LogisticRegression(C=8.0, max_iter=2000, solver="liblinear").fit(Ftr, Ytr[:, j])
            for j in range(2)]
    print(f"[A] trained in {time.time() - t:.0f}s")
    Pdev_A = np.column_stack([c.predict_proba(Fdev)[:, 1] for c in clfs])
    t = time.time()
    Pte_A = np.column_stack([c.predict_proba(Fte)[:, 1] for c in clfs])
    inf_A = time.time() - t
    thr_A = [best_threshold(Ydev[:, j], Pdev_A[:, j]) for j in range(2)]
    res = {"A_tfidf_lr@0.5": report("A: TF-IDF + LR @0.5", Yte, Pte_A, [0.5, 0.5]),
           "A_tfidf_lr@tuned": report("A: TF-IDF + LR, dev-tuned thresholds", Yte, Pte_A, thr_A)}
    print(f"[A] test inference (excl. vectorising) {inf_A:.2f}s")

    # ---------- Model B: kNN over code-token TF-IDF ----------
    t = time.time()
    Pdev_B, _ = knn_probs(Cdev, Ctr, Ytr, args.k)
    Pte_B, top1 = knn_probs(Cte, Ctr, Ytr, args.k)
    print(f"\n[B] kNN (k={args.k}) dev+test in {time.time() - t:.0f}s")
    for q in [0.99, 0.95, 0.9, 0.8]:
        print(f"[audit] test functions with a train neighbour at cosine >= {q}: {(top1 >= q).mean():.1%}")
    thr_B = [best_threshold(Ydev[:, j], Pdev_B[:, j]) for j in range(2)]
    res["B_knn@tuned"] = report("B: kNN, dev-tuned thresholds", Yte, Pte_B, thr_B)

    # ---------- A+B blend (stand-in for 'lexical + retrieval features') ----------
    Pdev_AB, Pte_AB = (Pdev_A + Pdev_B) / 2, (Pte_A + Pte_B) / 2
    thr_AB = [best_threshold(Ydev[:, j], Pdev_AB[:, j]) for j in range(2)]
    res["AB_blend@tuned"] = report("A+B average, dev-tuned thresholds", Yte, Pte_AB, thr_AB)

    # Breakdown: how does each model do on test items that are near-duplicates vs novel?
    novel = top1 < 0.9
    print(f"\n[breakdown] novel test functions (top-1 cosine < 0.9): {novel.mean():.1%}")
    for name, P, thr in [("A", Pte_A, thr_A), ("B", Pte_B, thr_B), ("A+B", Pte_AB, thr_AB)]:
        for j, task in enumerate(TASKS):
            f_n = f1_score(Yte[novel, j], P[novel, j] >= thr[j], zero_division=0)
            f_d = f1_score(Yte[~novel, j], P[~novel, j] >= thr[j], zero_division=0)
            print(f"  {name:4s} {task:14s} F1 novel={f_n:.3f}  near-dup={f_d:.3f}")

    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "results": res}, f, indent=2)
    print(f"\nsaved {args.out}; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
