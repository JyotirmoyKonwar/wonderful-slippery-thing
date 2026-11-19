"""Build the day 1-4 notebooks. Each one embeds the current cheap/common.py via %%writefile,
so it runs on Colab, Kaggle or locally without cloning the repo. Re-run after editing common.py:

    python cheap/make_notebooks.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = os.path.join(os.path.dirname(HERE), "notebooks")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def common_cells():
    with open(os.path.join(HERE, "common.py")) as f:
        src = f.read()
    return [
        md("## Shared code\nWrites `cheap/common.py` (generated from the repo; edit it there, not here)."),
        code("import os\nos.makedirs('cheap', exist_ok=True)"),
        code("%%writefile cheap/common.py\n" + src),
        code("""
import sys, json, time, importlib
sys.path.insert(0, "cheap")
import numpy as np, pandas as pd, scipy.sparse as sp
import common as C
importlib.reload(C)
try:
    display
except NameError:
    display = print
"""),
    ]


SETUP_NOTE = """
**Runtime:** CPU is enough for training (no GPU needed). Kaggle CPU (4 cores, 30 GB RAM) is the most
comfortable; Colab free (2 cores, 12 GB) works with the default settings. Set `SAMPLE = 20000` for a
quick dry run first.

The runtime/GFLOPs numbers printed here are for orientation. The official numbers must come from a
**Colab T4 instance** (the CPU of that instance runs this model), using the same timing loop.
"""


def save(name, cells):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                     "name": "python3"},
                                      "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    path = os.path.join(NB_DIR, name)
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
    print("wrote", path)


# ============================================================================ DAY 1
day1 = [
    md("""
# Day 1: MAT tag feature + one sparse linear model

**Question:** how far does a near-zero-compute model get once the MAT labelling rule is a feature?

* **MAT** in MADE-WIC means "the function has a comment with TODO, FIXME, XXX or HACK". The tag rule is
  fed to the model as an input feature (feature engineering, allowed), not applied after the model.
* **One model, two outputs:** a single sparse linear layer with 2 logits `[vulnerability, MAT]`
  over TF-IDF (code tokens, comment words, optional char n-grams) + a few dense features.
* Thresholds are tuned on the same 10% dev split the transformer notebooks use. The public test is
  scored once.

Expected: vuln F1 about 0.82, MAT F1 about 0.93, score about 0.92-0.93 (vs CodeT5-small 0.925 public / 0.892 hidden).
""" + SETUP_NOTE),
    code("!pip install -q datasets scikit-learn joblib  # torch is preinstalled on Colab/Kaggle"),
    md("## Settings"),
    code("""
RUN_NAME  = "day1_mat_linear"
SAMPLE    = 0        # >0: subsample train for a dry run (e.g. 20000)
CHAR_MAX  = 0        # char 3-5 grams; 300000 helps a little but needs ~25 GB RAM
CODE_MAX  = 400_000
EPOCHS    = 10
LR        = 3e-2
BS        = 512
ABLATION  = True     # also train the same model WITHOUT the dense/MAT features, for the paper table
REPS      = 10       # official timing repetitions
INFER_BS  = 4096
"""),
    *common_cells(),
    code("""
OUT = C.output_dir(RUN_NAME)
d = C.load_data(sample=SAMPLE)
"""),
    md("## 1. The MAT rule on its own\nThe rule has no parameters, so this is a clean reference. Neural models so far: MAT F1 0.907 (CodeT5-small) to 0.919 (UniXcoder)."),
    code("""
for split in ["dev", "te"]:
    r = np.array([C.mat_tag(x) for x in d["X" + split]])
    y = d["Y" + split][:, 1]
    from sklearn.metrics import f1_score, precision_score, recall_score
    print(f"{split:4s} MAT rule: P {precision_score(y, r):.4f} R {recall_score(y, r):.4f} F1 {f1_score(y, r):.4f}")
"""),
    md("## 2. Features\nDense features: the MAT tag (and per-tag counts), comment presence/size, function size. Featurising the test split is timed separately (`prep_s`), like tokenisation in the official notebook."),
    code("""
DAY1_DENSE = ["mat_tag", "mat_tag_count", "tag_todo", "tag_fixme", "tag_xxx", "tag_hack",
              "has_comment", "n_comments", "comment_chars", "n_chars", "n_lines"]
cols = [C.FEATURE_NAMES.index(n) for n in DAY1_DENSE]
t = time.time()
Dtr = C.hand_feature_matrix(d["Xtr"])[:, cols]
Ddev = C.hand_feature_matrix(d["Xdev"])[:, cols]
print(f"hand features train+dev {time.time()-t:.0f}s")

fz = C.LexicalFeaturizer(code_max=CODE_MAX, char_max=CHAR_MAX)
t = time.time()
Xtr = fz.fit_transform(d["Xtr"], Dtr)
Xdev = fz.transform(d["Xdev"], Ddev)
print(f"vectorised train+dev in {time.time()-t:.0f}s -> {Xtr.shape[1]:,} features, nnz/row {Xtr.nnz/Xtr.shape[0]:.0f}")

t = time.time()
Xte = fz.transform(d["Xte"], C.hand_feature_matrix(d["Xte"])[:, cols])
prep_s = time.time() - t
print(f"test featurisation (preprocessing, not in the official timer) {prep_s:.1f}s")
k = len(DAY1_DENSE)
"""),
    md("## 3. Ablation: same model without the dense/MAT features"),
    code("""
abl = None
if ABLATION:
    m0, log0 = C.train_wide_linear(Xtr[:, :-k], d["Ytr"], Xdev[:, :-k], d["Ydev"], epochs=EPOCHS, lr=LR, bs=BS)
    thr0 = log0[int(np.argmax([l["dev"]["Average"]["f1"] for l in log0]))]["thr"]
    P0 = C.predict_wide_linear(m0, Xte[:, :-k])
    abl = C.scores(d["Yte"], P0, thr0)
    display(C.score_table(abl))
"""),
    md("## 4. Train the model with the MAT feature"),
    code("""
model, log = C.train_wide_linear(Xtr, d["Ytr"], Xdev, d["Ydev"], epochs=EPOCHS, lr=LR, bs=BS)
best = log[int(np.argmax([l["dev"]["Average"]["f1"] for l in log]))]
thr = best["thr"]
print("selected epoch", best["epoch"], "dev mean F1", round(best["dev"]["Average"]["f1"], 4), "thresholds", thr)
Pdev = C.predict_wide_linear(model, Xdev)
"""),
    md("## 5. Public test: F1, official-style timing, composite score"),
    code("""
import torch
torch.set_num_threads(os.cpu_count())
batches = [C.csr_to_torch(Xte[s:s + INFER_BS]) for s in range(0, Xte.shape[0], INFER_BS)]
predict_batch = lambda b: torch.sigmoid(model(b)).numpy()
Pte, runtime, gflops_prof = C.timed_predict(predict_batch, batches, reps=REPS)
gflops_analytic = (2 * Xte.nnz * 2 + 4 * Xte.shape[0]) / 1e9   # sparse multiply-adds for 2 outputs

res = C.scores(d["Yte"], Pte, thr)
display(C.score_table(res))
rep = C.score_report(res["Average"]["f1"], runtime, gflops_prof, gflops_analytic, prep_s)
"""),
    md("### Per project group\nOSPR rows (Linux Kernel, Chromium, Firefox) carry only the rule-based W label; Devign/Big-Vul rows add commit-based labels."),
    code("""
display(C.by_group(d["Yte"], Pte, thr, d["Gte"]))
"""),
    md("## 6. Save"),
    code("""
import joblib
np.save(f"{OUT}/dev_probs.npy", Pdev); np.save(f"{OUT}/test_probs.npy", Pte)
torch.save(model.state_dict(), f"{OUT}/model.pt")
joblib.dump({"featurizer": fz, "dense_cols": DAY1_DENSE}, f"{OUT}/featurizer.joblib")
json.dump({"settings": dict(SAMPLE=SAMPLE, CHAR_MAX=CHAR_MAX, CODE_MAX=CODE_MAX, EPOCHS=EPOCHS, LR=LR, BS=BS),
           "thresholds": thr, "test": res, "ablation_no_dense": abl, "score": rep,
           "log": [{k: v for k, v in l.items()} for l in log]},
          open(f"{OUT}/results.json", "w"), indent=2, default=float)
print("saved to", OUT)
"""),
]

# ============================================================================ DAY 2
day2 = [
    md("""
# Day 2: where do the errors come from?

**Question:** is the remaining vulnerability error on rows labelled by the W rules (learnable,
deterministic) or on Devign/Big-Vul rows (commit-based labels, hard for everyone)? The answer decides
how much effort the day 3-4 hand features deserve.

What this notebook does (standalone, does not need day 1 outputs):
1. Label structure per project group.
2. How much the two known rules explain (MAT tag rule; dangerous-call rule for vulnerability).
3. Why the MAT rule misses positives.
4. Out-of-fold predictions of the cheap linear model over the whole train split, broken down by group.
5. The same breakdown for your neural models, if you point it at their `test_probs.npy` + `best.json`.
6. "Ceiling" check: mean F1 if every OSPR row were predicted perfectly.
7. Error CSVs for manual review.

`Projectname` is only used for this analysis, never as a model input.
""" + SETUP_NOTE),
    code("!pip install -q datasets scikit-learn  # torch is preinstalled on Colab/Kaggle"),
    md("## Settings\n`NEURAL_RUNS`: folders that contain `test_probs.npy` and `best.json` (the CodeT5-small / UniXcoder notebooks save them to Drive). Missing folders are skipped."),
    code("""
RUN_NAME = "day2_error_analysis"
SAMPLE   = 0          # >0 for a dry run
N_FOLDS  = 3
EPOCHS   = 8
NEURAL_RUNS = {
    "CodeT5-small": "/content/drive/MyDrive/nlbse27_runs/codet5_small_len512",
    "UniXcoder":    "/content/drive/MyDrive/nlbse27_runs/unixcoder_len512",
    # Kaggle: "/kaggle/input/<your-dataset>/codet5_small_len512"
}
"""),
    *common_cells(),
    code("""
OUT = C.output_dir(RUN_NAME)
d = C.load_data(sample=SAMPLE)
X, Y, G, P = d["Xall"], d["Yall"], d["Gall"], np.array(d["Pall"])
"""),
    md("## 1. Label structure"),
    code("""
df = pd.DataFrame({"group": G, "project": P, "vuln": Y[:, 0], "mat": Y[:, 1]})
display(df.groupby("group").agg(n=("vuln", "size"), vuln_rate=("vuln", "mean"), mat_rate=("mat", "mean"),
                                vuln_pos=("vuln", "sum"), mat_pos=("mat", "sum")).round(4))
display(df.groupby(["group", "project"]).agg(n=("vuln", "size"), vuln_rate=("vuln", "mean"),
                                             mat_rate=("mat", "mean")).round(3))
"""),
    md("## 2. How much do simple rules explain?\nHand features are computed once here and reused below."),
    code("""
t = time.time()
H = C.hand_feature_matrix(X)
Hte = C.hand_feature_matrix(d["Xte"])
F = {n: i for i, n in enumerate(C.FEATURE_NAMES)}
print(f"hand features {time.time()-t:.0f}s")

df["mat_rule"] = H[:, F["mat_tag"]] > 0
danger = ["call_memcpy", "call_memset", "call_sprintf", "call_strcpy", "call_strncpy", "call_strcat",
          "call_vsprintf", "call_gets", "call_malloc", "call_kcalloc"]
df["api_rule"] = (H[:, [F[n] for n in danger]].sum(1) > 0)
df["has_comment"] = H[:, F["has_comment"]] > 0

def rule_stats(g):
    out = {}
    for name, rule, y in [("MAT tag", "mat_rule", "mat"), ("dangerous call", "api_rule", "vuln")]:
        r, t = g[rule], g[y]
        tp = (r & (t == 1)).sum()
        out[f"{name}: precision"] = tp / max(r.sum(), 1)
        out[f"{name}: recall"] = tp / max((t == 1).sum(), 1)
    return pd.Series(out)
display(df.groupby("group").apply(rule_stats).round(4))
"""),
    md("## 3. MAT rule misses\nIf most misses have no comment at all, the tag sat in the leading comment above the function, which `Function` doesn't contain. Those are unrecoverable."),
    code("""
fn = df[(df.mat == 1) & ~df.mat_rule]
print(f"MAT positives missed by the rule: {len(fn)} of {(df.mat == 1).sum()}")
print(f"  with no comment at all: {(~fn.has_comment).mean():.1%}")
print(f"  with a comment but no tag: {fn.has_comment.mean():.1%}")
print("misses by group:", fn.group.value_counts().to_dict())
print("\\nsample comments of misses that do have comments:")
for i in fn[fn.has_comment].sample(min(10, int(fn.has_comment.sum())), random_state=0).index:
    print("  ", repr(C.comments(X[i])[:160]))
fp = df[(df.mat == 0) & df.mat_rule]
print(f"\\nrule false positives: {len(fp)}")
for i in fp.head(8).index:
    print("  ", repr(C.comments(X[i])[:160]))
"""),
    md("## 4. Out-of-fold cheap model over the whole train split\nSame model as day 1 (TF-IDF + MAT/size features, one sparse linear layer). The vectoriser is fitted once on all train text (unsupervised); the classifier is cross-fitted. Thresholds are tuned on the OOF predictions."),
    code("""
from sklearn.model_selection import StratifiedKFold
DAY1_DENSE = ["mat_tag", "mat_tag_count", "tag_todo", "tag_fixme", "tag_xxx", "tag_hack",
              "has_comment", "n_comments", "comment_chars", "n_chars", "n_lines"]
cols = [F[n] for n in DAY1_DENSE]
fz = C.LexicalFeaturizer(code_max=300_000)
t = time.time()
XA = fz.fit_transform(X, H[:, cols]); XT = fz.transform(d["Xte"], Hte[:, cols])
print(f"vectorised in {time.time()-t:.0f}s -> {XA.shape}")

oof = np.zeros((len(X), 2), np.float32); Pte_cheap = np.zeros((len(d["Xte"]), 2), np.float32)
skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=0)
for k, (a, b) in enumerate(skf.split(np.zeros(len(Y)), [f"{p}{q}" for p, q in Y])):
    print(f"--- fold {k+1}/{N_FOLDS}")
    m, _ = C.train_wide_linear(XA[a], Y[a], XA[b], Y[b], epochs=EPOCHS, verbose=True)
    oof[b] = C.predict_wide_linear(m, XA[b])
    Pte_cheap += C.predict_wide_linear(m, XT) / N_FOLDS
thr_cheap = C.best_thresholds(Y, oof)
print("OOF thresholds", thr_cheap)
print("\\nTRAIN (out-of-fold), by group:")
display(C.by_group(Y, oof, thr_cheap, G))
print("PUBLIC TEST (fold-averaged), by group:")
display(C.by_group(d["Yte"], Pte_cheap, thr_cheap, d["Gte"]))
"""),
    md("## 5. Your neural models on the public test, by group"),
    code("""
models = {"cheap linear (OOF thr)": (Pte_cheap, thr_cheap)}
for name, path in NEURAL_RUNS.items():
    pp, bp = os.path.join(path, "test_probs.npy"), os.path.join(path, "best.json")
    if os.path.exists(pp) and os.path.exists(bp):
        if SAMPLE:
            print(f"skip {name}: SAMPLE>0 changes the test rows"); continue
        models[name] = (np.load(pp), json.load(open(bp))["thresholds"])
        print(f"loaded {name}")
    else:
        print(f"not found, skipped: {name} ({path})")
tabs = []
for name, (Pm, th) in models.items():
    t_ = C.by_group(d["Yte"], Pm, th, d["Gte"]); t_.insert(0, "model", name); tabs.append(t_)
bygroup = pd.concat(tabs)
display(bygroup[bygroup.task == "Vulnerability"].pivot(index="group", columns="model", values="f1").round(4))
display(bygroup[bygroup.task == "MAT"].pivot(index="group", columns="model", values="f1").round(4))
"""),
    md("## 6. Ceiling check\nWhat would test mean F1 be if every OSPR (W-only) row were predicted perfectly, or if every Devign/Big-Vul row were? The bigger gain shows where to spend days 3-4."),
    code("""
osp = d["Gte"] == "OSPR (W only)"
rows = []
for name, (Pm, th) in models.items():
    base = C.scores(d["Yte"], Pm, th)["Average"]["f1"]
    for label, mask in [("OSPR perfect", osp), ("Devign/Big-Vul perfect", ~osp)]:
        Pp = Pm.copy()
        Pp[mask] = d["Yte"][mask]   # probabilities 0/1 equal to the label
        th2 = [min(t, 0.99) for t in th]
        rows.append(dict(model=name, scenario=label, mean_f1_now=base,
                         mean_f1_if=C.scores(d["Yte"], Pp, th2)["Average"]["f1"]))
ceil = pd.DataFrame(rows); ceil["gain"] = ceil.mean_f1_if - ceil.mean_f1_now
display(ceil.round(4))
"""),
    md("## 7. Vulnerability errors by function length and by dangerous-call presence (train OOF)"),
    code("""
pred = oof[:, 0] >= thr_cheap[0]
df["len_decile"] = pd.qcut(H[:, F["n_chars"]], 10, labels=False, duplicates="drop")
df["err"] = pred != (df.vuln == 1)
df["fn"] = (~pred) & (df.vuln == 1); df["fp"] = pred & (df.vuln == 0)
display(df.groupby("len_decile").agg(n=("err", "size"), vuln_rate=("vuln", "mean"), error_rate=("err", "mean"),
                                     fn=("fn", "sum"), fp=("fp", "sum")).round(3))
display(df.groupby(["group", "api_rule"]).agg(n=("err", "size"), vuln_rate=("vuln", "mean"),
                                              error_rate=("err", "mean")).round(3))
"""),
    md("## 8. Error files for manual review\nMost confident false negatives/positives per group. Read 20-30 OSPR false negatives: whatever pattern they share is a candidate hand feature for day 3-4."),
    code("""
df["p_vuln"] = oof[:, 0]
for g in sorted(set(G)):
    sub = df[df.group == g]
    fnr = sub[sub.fn].sort_values("p_vuln").head(200)
    fpr = sub[sub.fp].sort_values("p_vuln", ascending=False).head(200)
    for kind, part in [("FN", fnr), ("FP", fpr)]:
        part = part.assign(function=[X[i] for i in part.index])
        part[["project", "p_vuln", "vuln", "function"]].to_csv(
            f"{OUT}/vuln_{kind}_{g.split()[0]}.csv", index=False)
json.dump({"by_group_test": bygroup.to_dict("records"), "ceiling": ceil.to_dict("records"),
           "oof_thresholds": thr_cheap}, open(f"{OUT}/summary.json", "w"), indent=2, default=float)
np.save(f"{OUT}/oof_cheap.npy", oof)
print("saved to", OUT, os.listdir(OUT))
"""),
]

# ============================================================================ DAY 3-4
day34 = [
    md("""
# Days 3-4: CWE-inspired hand features + one gradient-boosted model

**Question:** can rule-like features lift vulnerability F1 of a near-zero-compute model to 0.90+?
At that point the composite score is about 0.95, above any transformer we have.

* ~260 hand features from `common.hand_features`: calls to dangerous/allocation/copy functions,
  `sizeof` on pointers or dereferences, allocations without a NULL check, size arithmetic in
  allocations, double frees, fixed-size arrays, switch without default, case without break,
  assignment in conditions, `<=` loop bounds, casts, lock imbalance, format strings, size/shape,
  and the MAT tag features. These are **written from CWE knowledge, not copied from the WeakSATD
  rules** (ask the organisers before using those).
* Plus binary presence of the 20k most frequent code tokens.
* **One model:** LightGBM multiclass over the 4 joint labels `[0,0] [0,1] [1,0] [1,1]`.
  P(vuln) = P([1,0]) + P([1,1]); P(MAT) = P([0,1]) + P([1,1]).
* Variant B: the day-1 sparse linear model with these hand features added (also one model).

Iterate: look at the feature audit (section 2) and the day-2 error CSVs, add features to
`cheap/common.py`, rerun `python cheap/make_notebooks.py`.
""" + SETUP_NOTE),
    code("!pip install -q datasets scikit-learn lightgbm joblib"),
    md("## Settings"),
    code("""
RUN_NAME     = "day34_cwe_lgbm"
SAMPLE       = 0        # >0 for a dry run
TOKEN_MAX    = 20_000   # binary code-token presence features
LGB_PARAMS   = dict(objective="multiclass", num_class=4, learning_rate=0.08, num_leaves=127,
                    min_data_in_leaf=20, feature_fraction=0.4, bagging_fraction=0.8, bagging_freq=1,
                    lambda_l2=1.0, max_bin=63, verbose=-1, force_col_wise=True, seed=0)
ROUNDS       = 2000
EARLY_STOP   = 100
RUN_LINEAR   = True     # variant B
REPS         = 10
INFER_BS     = 8192
"""),
    *common_cells(),
    code("""
OUT = C.output_dir(RUN_NAME)
d = C.load_data(sample=SAMPLE)
t = time.time()
Htr, Hdev = C.hand_feature_matrix(d["Xtr"]), C.hand_feature_matrix(d["Xdev"])
t1 = time.time(); Hte = C.hand_feature_matrix(d["Xte"]); hand_te_s = time.time() - t1
print(f"hand features {time.time()-t:.0f}s ({Htr.shape[1]} features)")
"""),
    md("## 2. Feature audit (train)\nFor each feature: how often it fires, vulnerability rate when it fires, and share of all vulnerable functions it covers. High-precision, high-coverage features look like the labelling rules."),
    code("""
yv = d["Ytr"][:, 0]
on = Htr > 0
audit = pd.DataFrame({"feature": C.FEATURE_NAMES, "fires": on.mean(0),
                      "vuln_rate_when_fires": (on & (yv[:, None] == 1)).sum(0) / np.maximum(on.sum(0), 1),
                      "coverage_of_vuln": (on & (yv[:, None] == 1)).sum(0) / max(yv.sum(), 1)})
audit = audit[audit.fires > 0.001]
print("base vuln rate", round(yv.mean(), 4))
print("\\nhighest precision (fires on >= 0.1% of rows):")
display(audit.sort_values("vuln_rate_when_fires", ascending=False).head(30).round(4))
print("\\nlowest (negative evidence):")
display(audit.sort_values("vuln_rate_when_fires").head(15).round(4))
audit.to_csv(f"{OUT}/feature_audit.csv", index=False)
"""),
    md("## 3. Token presence features"),
    code("""
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_]*", binary=True, lowercase=False,
                     min_df=20, max_features=TOKEN_MAX, dtype=np.float32)
t = time.time()
Ttr = cv.fit_transform([C.strip_comments(x) for x in d["Xtr"]])
Tdev = cv.transform([C.strip_comments(x) for x in d["Xdev"]])
t1 = time.time(); Tte = cv.transform([C.strip_comments(x) for x in d["Xte"]]); tok_te_s = time.time() - t1
print(f"tokens {time.time()-t:.0f}s -> {Ttr.shape[1]} features")
names = list(C.FEATURE_NAMES) + [f"tok_{w}" for w in cv.get_feature_names_out()]
Xtr = sp.hstack([sp.csr_matrix(Htr), Ttr], format="csr")
Xdev = sp.hstack([sp.csr_matrix(Hdev), Tdev], format="csr")
Xte = sp.hstack([sp.csr_matrix(Hte), Tte], format="csr")
prep_s = hand_te_s + tok_te_s
joint = lambda Y: Y[:, 0] * 2 + Y[:, 1]          # 0=[0,0] 1=[0,1] 2=[1,0] 3=[1,1]
to_two = lambda Q: np.column_stack([Q[:, 2] + Q[:, 3], Q[:, 1] + Q[:, 3]])
"""),
    md("## 4. LightGBM (one multiclass model)"),
    code("""
import lightgbm as lgb
dtr = lgb.Dataset(Xtr, joint(d["Ytr"]), feature_name=names, free_raw_data=False)
ddev = lgb.Dataset(Xdev, joint(d["Ydev"]), reference=dtr)
t = time.time()
gbm = lgb.train(LGB_PARAMS, dtr, ROUNDS, valid_sets=[ddev], valid_names=["dev"],
                callbacks=[lgb.early_stopping(EARLY_STOP), lgb.log_evaluation(100)])
print(f"trained in {(time.time()-t)/60:.1f} min, best iteration {gbm.best_iteration}")
Pdev = to_two(gbm.predict(Xdev, num_iteration=gbm.best_iteration))
thr = C.best_thresholds(d["Ydev"], Pdev)
r = C.scores(d["Ydev"], Pdev, thr)
print("dev:", {k: round(v["f1"], 4) for k, v in r.items()}, "thresholds", thr)
"""),
    md("## 5. Public test: F1, timing, score"),
    code("""
nthreads = os.cpu_count()
batches = [Xte[s:s + INFER_BS] for s in range(0, Xte.shape[0], INFER_BS)]
predict_batch = lambda b: to_two(gbm.predict(b, num_iteration=gbm.best_iteration, num_threads=nthreads))
Pte, runtime, gflops_prof = C.timed_predict(predict_batch, batches, reps=REPS)

# analytic compute: one comparison per tree level visited (count it as 1 FLOP)
tdf = gbm.trees_to_dataframe()
tdf = tdf[tdf.tree_index < gbm.best_iteration * 4]
depth = tdf.groupby("tree_index").node_depth.max().mean()
n_trees = tdf.tree_index.nunique()
gflops_analytic = Xte.shape[0] * n_trees * depth / 1e9
print(f"{n_trees} trees, mean max depth {depth:.1f}")

res = C.scores(d["Yte"], Pte, thr)
display(C.score_table(res))
rep = C.score_report(res["Average"]["f1"], runtime, gflops_prof, gflops_analytic, prep_s)
display(C.by_group(d["Yte"], Pte, thr, d["Gte"]))
"""),
    md("## 6. What the model uses\nTop features by gain. Hand features near the top that you did not expect are worth refining; token features near the top hint at a rule you haven't written yet."),
    code("""
imp = pd.DataFrame({"feature": names, "gain": gbm.feature_importance("gain")}).sort_values("gain", ascending=False)
imp["share"] = imp.gain / imp.gain.sum()
display(imp.head(40).round(4))
imp.to_csv(f"{OUT}/importance.csv", index=False)
"""),
    md("## 7. Variant B: sparse linear model + TF-IDF + all hand features"),
    code("""
resB = repB = None
if RUN_LINEAR:
    import torch
    fz = C.LexicalFeaturizer(code_max=400_000)
    XtrB, XdevB = fz.fit_transform(d["Xtr"], Htr), fz.transform(d["Xdev"], Hdev)
    t1 = time.time(); XteB = fz.transform(d["Xte"], Hte); prepB = time.time() - t1 + hand_te_s
    mB, logB = C.train_wide_linear(XtrB, d["Ytr"], XdevB, d["Ydev"], epochs=10)
    thrB = logB[int(np.argmax([l["dev"]["Average"]["f1"] for l in logB]))]["thr"]
    bB = [C.csr_to_torch(XteB[s:s + 4096]) for s in range(0, XteB.shape[0], 4096)]
    PteB, rtB, gfB = C.timed_predict(lambda b: torch.sigmoid(mB(b)).numpy(), bB, reps=REPS)
    resB = C.scores(d["Yte"], PteB, thrB)
    display(C.score_table(resB))
    repB = C.score_report(resB["Average"]["f1"], rtB, gfB, (4 * XteB.nnz) / 1e9, prepB)
    display(C.by_group(d["Yte"], PteB, thrB, d["Gte"]))
"""),
    md("## 8. Save"),
    code("""
import joblib
gbm.save_model(f"{OUT}/lgbm.txt", num_iteration=gbm.best_iteration)
joblib.dump({"count_vectorizer": cv, "feature_names": names}, f"{OUT}/features.joblib")
np.save(f"{OUT}/dev_probs.npy", Pdev); np.save(f"{OUT}/test_probs.npy", Pte)
json.dump({"settings": dict(SAMPLE=SAMPLE, TOKEN_MAX=TOKEN_MAX, LGB_PARAMS=LGB_PARAMS, ROUNDS=ROUNDS),
           "best_iteration": gbm.best_iteration, "thresholds": thr, "test": res, "score": rep,
           "linear_variant": {"test": resB, "score": repB}},
          open(f"{OUT}/results.json", "w"), indent=2, default=float)
print("saved to", OUT)
"""),
]

if __name__ == "__main__":
    save("day1_mat_feature_linear.ipynb", day1)
    save("day2_error_analysis.ipynb", day2)
    save("day34_cwe_features_lgbm.ipynb", day34)
