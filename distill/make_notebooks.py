"""Build the teacher-ensemble distillation notebooks (DISTILLATION_PLAN.md) into notebooks/kd*.ipynb.

Each notebook embeds the current distill/kdlib.py (and cheap/common.py or hybrid/*.py where
needed) via %%writefile, so it runs on Kaggle/Colab without cloning the repo. Re-run after
editing any of those files:

    python distill/make_notebooks.py

Order and hardware (outputs of one notebook are inputs of the next; on Kaggle attach the
earlier notebook's output with "Add data", it is found automatically under /kaggle/input):

    kd0_ensemble_gate         GPU   step 0: is ensembling worth it? (existing checkpoints, dev only)
    kd1_teacher_crossfit      GPU   2-fold cross-fitted UniXcoder + CodeT5-small -> OOF logits
    kd2_lexical_teacher       CPU   same 2 folds, TF-IDF + MAT-tag wide linear -> OOF logits
    kd3_stack_soft_targets    CPU   calibrate, stack, gate -> soft_targets.npz
    kd4_student_s1_linear     CPU*  S1 wide linear, labels-only vs KD   (*time it on the T4 VM)
    kd5_student_s2_hybrid     GPU   S2 hybrid wide-and-deep, labels-only vs KD
    kd6_student_s3_codet5     GPU   S3/S4 truncated CodeT5-small + domain tokenizer, labels-only vs KD
    kd7_compare_students      CPU   paired bootstrap, composite score, decision table

Every notebook has a `# SETTINGS` cell; SAMPLE/MAX_STEPS there are for smoke tests only.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NB_DIR = os.path.join(ROOT, "notebooks")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def embed(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return code(f"%%writefile {rel}\n" + f.read())


def lib_cells(extra=()):
    dirs = sorted({os.path.dirname(p) for p in ("distill/kdlib.py", *extra)})
    cells = [md("## Shared code\nWritten from the repo (edit `distill/kdlib.py` there and re-run "
                "`python distill/make_notebooks.py`, not here)."),
             code("import os\n" + "\n".join(f"os.makedirs({d!r}, exist_ok=True)" for d in dirs)),
             embed("distill/kdlib.py")]
    cells += [embed(p) for p in extra]
    imp = """
import sys, json, time, gc, importlib
sys.path.insert(0, "distill")
import numpy as np, pandas as pd
import kdlib as K
importlib.reload(K)
try:
    display
except NameError:
    display = print
"""
    if "cheap/common.py" in extra:
        imp += """sys.path.insert(0, "cheap")
import common as CH   # cheap/common.py: LexicalFeaturizer, CWE-style hand features
importlib.reload(CH)
"""
    cells.append(code(imp))
    return cells


PIP = code("!pip install -q datasets scikit-learn joblib  # torch + transformers are preinstalled on Kaggle/Colab")
GPU = code("!nvidia-smi --query-gpu=name,memory.total --format=csv || echo 'no GPU'")


def save(name, cells):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                     "name": "python3"},
                                      "language_info": {"name": "python"}, "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    with open(os.path.join(NB_DIR, name), "w") as f:
        json.dump(nb, f, indent=1)
    print("wrote", os.path.join("notebooks", name))


# ============================================================================ kd0
kd0 = [
    md("""
# kd0 — Step 0: is a teacher ensemble worth it? (dev only)

Re-runs the **existing** full-data checkpoints on the dev split (which neither model trained on):
* UniXcoder-base (`notebooks/UniXcoder_finetune_kaggle_res.ipynb`, run `unixcoder_base_len512`)
* CodeT5-small (`notebooks/CodeT5_small_finetune_kaggle.ipynb`, run `codet5_small_len512`)

and compares UniXcoder alone with a calibrated average / logistic stack of both (+ the MAT tag regex).
Combiners are fitted and scored with 2-fold cross-fitting **inside dev**, so the comparison is fair.

**Gate:** if the best ensemble beats UniXcoder (+regex) by less than `GATE` mean F1, skip CodeT5-small
in `kd1` and distil from UniXcoder + regex only.

**Runtime:** Kaggle T4, about 5 min. Attach the two runs' outputs (their `model.pt`) as input data,
or set the paths below.
"""),
    GPU, PIP,
    md("## Settings"),
    code("""
# SETTINGS
UNIX_CKPT = ""   # path to unixcoder_base_len512/model.pt; "" = search runs/ and /kaggle/input
T5S_CKPT  = ""   # path to codet5_small_len512/model.pt;   "" = search
UNIX_ID, T5S_ID = "microsoft/unixcoder-base", "Salesforce/codet5-small"
MAX_LEN   = 512
GATE      = 0.003
SAMPLE    = 0       # smoke tests only
RANDOM_INIT_OK = False   # smoke tests only: use untrained weights when no checkpoint is found
"""),
    *lib_cells(),
    code("""
device, amp = K.setup(0)
OUT = K.output_dir("kd0_ensemble_gate")
d = K.load_data(sample=SAMPLE)
Xdev, Ydev = K.rows(d, d["idx_dev"]), d["Y"][d["idx_dev"]]
regex = np.array([K.mat_tag(x) for x in Xdev], float)
"""),
    md("## Dev logits of the existing checkpoints"),
    code("""
import torch

def find_ckpt(given, run_name):
    if given:
        return given
    hits = [p for p in K.find_files("model.pt") if run_name in p]
    if hits:
        return hits[0]
    if RANDOM_INIT_OK:
        print(f"!! no checkpoint for {run_name}: using untrained weights (smoke test)")
        return None
    raise FileNotFoundError(f"no model.pt for {run_name}: set the path in SETTINGS or attach the run as input")

Z = {}
for name, mid, given, run in [("unixcoder", UNIX_ID, UNIX_CKPT, "unixcoder_base_len512"),
                              ("codet5_small", T5S_ID, T5S_CKPT, "codet5_small_len512")]:
    ck = find_ckpt(given, run)
    tok = K.load_tok(mid)
    model = K.make_classifier(K.build_encoder(mid))
    if ck:
        model.load_state_dict(torch.load(ck, map_location="cpu")); print(name, "<-", ck)
    model.to(device)
    t = time.time()
    Z[name] = K.predict_logits(model, K.pretokenize(tok, Xdev, MAX_LEN), tok.pad_token_id, device, amp)
    print(f"{name}: dev logits in {time.time() - t:.0f}s")
    del model; gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None
np.savez(f"{OUT}/dev_logits.npz", idx_dev=d["idx_dev"], **Z)
"""),
    md("## Single teachers vs ensembles (all with MAT = max(model, regex), thresholds tuned on dev)"),
    code("""
rows_ = []
for name, z in Z.items():
    rows_.append(dict(candidate=f"{name} alone", **K.eval_logits(Ydev, z, regex=regex)))
for name, z in Z.items():
    rows_.append(dict(candidate=f"{name} + regex stack",
                      **K.eval_logits(Ydev, K.combine_crossfit([z], regex, Ydev, "stack"), regex=regex)))
both = [Z["unixcoder"], Z["codet5_small"]]
for method in ["avg", "stack"]:
    rows_.append(dict(candidate=f"ensemble {method}",
                      **K.eval_logits(Ydev, K.combine_crossfit(both, regex, Ydev, method), regex=regex)))
tab = pd.DataFrame(rows_).set_index("candidate")
display(tab.round(4))

ref = tab.loc[["unixcoder alone", "unixcoder + regex stack"], "mean_f1"].max()
ens = tab.loc[["ensemble avg", "ensemble stack"], "mean_f1"].max()
gain = ens - ref
decision = "ENSEMBLE (train CodeT5-small teachers in kd1)" if gain >= GATE else "UNIXCODER + REGEX ONLY (skip CodeT5-small in kd1)"
print(f"best ensemble {ens:.4f} vs UniXcoder {ref:.4f}: gain {gain:+.4f} (gate {GATE}) -> {decision}")
K.save_json({"table": tab.reset_index().to_dict("records"), "gain": gain, "gate": GATE, "decision": decision},
            f"{OUT}/gate.json")
"""),
]

# ============================================================================ kd1
kd1 = [
    md("""
# kd1 — Cross-fitted teachers (out-of-fold logits)

The existing checkpoints saw almost all of `train`, so on those rows their outputs just copy the
labels. Here each teacher is trained twice, once per half of the train portion (2 folds, stratified,
exact duplicates kept in one fold), and predicts the **other** half. Every train row ends up with a
logit from a teacher that never saw it. Each job also predicts the dev split.

Recipes are the earlier full-data ones (same epochs, LR, batch size), on half the data:

| Teacher | Recipe | T4 time per fold (est.) |
|---|---|---|
| UniXcoder-base | 4 ep · BS 16 · LR 2e-5 / head 5e-4 | ~100 min train + ~5 min predict |
| CodeT5-small | 5 ep · BS 32 · LR 1e-4 / head 1e-3 | ~50 min train + ~2 min predict |

`JOBS` runs sequentially (~5.5 h for all four, inside one 12 h Kaggle session). Each job is
**resumable** (`last.pt` at every evaluation) and is skipped once its `teacher_*.npz` exists, so after a
disconnect just re-run with the previous output attached. You can also split `JOBS` across sessions.
If `kd0` said "UniXcoder + regex only", drop the CodeT5-small jobs.

Output per job: `kd_teacher_{name}_fold{k}/teacher_{name}_fold{k}.npz` (logits on held-out fold `k` + dev).
"""),
    GPU, PIP,
    md("## Settings"),
    code("""
# SETTINGS
JOBS = [("unixcoder", 0), ("unixcoder", 1), ("codet5_small", 0), ("codet5_small", 1)]
TEACHERS = {
    "unixcoder":    dict(model_id="microsoft/unixcoder-base", epochs=4, bs=16, lr=2e-5, head_lr=5e-4),
    "codet5_small": dict(model_id="Salesforce/codet5-small",  epochs=5, bs=32, lr=1e-4, head_lr=1e-3),
}
N_FOLDS   = 2
MAX_LEN   = 512
MICRO_BS  = 0        # 0 = full batch per forward pass; lower (e.g. 8) on OOM, effective batch stays the same
EVALS_PER_EPOCH = 4
PREDICT_TEST = False # test logits are not needed for distillation
SEED      = 0
SAMPLE    = 0        # smoke tests only
MAX_STEPS = 0        # smoke tests only
"""),
    *lib_cells(),
    code("""
import torch
device, amp = K.setup(SEED)
d = K.load_data(sample=SAMPLE)
folds = K.make_folds(d, N_FOLDS)
Xdev, Ydev = K.rows(d, d["idx_dev"]), d["Y"][d["idx_dev"]]
"""),
    md("## Train and predict, job by job"),
    code("""
for name, k in JOBS:
    cfg = TEACHERS[name]
    out = K.output_dir(f"kd_teacher_{name}_fold{k}")
    dest = f"{out}/teacher_{name}_fold{k}.npz"
    done = [p for p in K.find_files(f"teacher_{name}_fold{k}.npz")]
    if done:
        print(f"== {name} fold {k}: already done ({done[0]}), skipping"); continue
    print(f"\\n== {name} fold {k}: train on folds != {k}, predict fold {k} ==")
    K.set_seed(SEED)
    tr_idx, ho_idx = d["idx_tr"][folds != k], d["idx_tr"][folds == k]
    tok = K.load_tok(cfg["model_id"])
    t = time.time()
    S_tr, S_ho, S_dev = (K.pretokenize(tok, K.rows(d, i), MAX_LEN) for i in (tr_idx, ho_idx, d["idx_dev"]))
    print(f"tokenised in {time.time() - t:.0f}s")
    model = K.make_classifier(K.build_encoder(cfg["model_id"])).to(device)
    K.restore_last(out)
    t = time.time()
    best, log = K.train_classifier(model, S_tr, d["Y"][tr_idx], S_dev, Ydev, tok.pad_token_id, device, amp, out,
                                   epochs=cfg["epochs"], bs=cfg["bs"], micro_bs=MICRO_BS or None, lr=cfg["lr"],
                                   head_lr=cfg["head_lr"], evals_per_epoch=EVALS_PER_EPOCH, seed=SEED,
                                   max_steps=MAX_STEPS)
    train_min = (time.time() - t) / 60
    t = time.time()
    z_ho = K.predict_logits(model, S_ho, tok.pad_token_id, device, amp)
    z_dev = K.predict_logits(model, S_dev, tok.pad_token_id, device, amp)
    z_te = (K.predict_logits(model, K.pretokenize(tok, d["Xte"], MAX_LEN), tok.pad_token_id, device, amp)
            if PREDICT_TEST else None)
    r_ho = K.eval_logits(d["Y"][ho_idx], z_ho, regex=np.array([K.mat_tag(x) for x in K.rows(d, ho_idx)], float))
    print(f"held-out fold {k}: vuln F1 {r_ho['vuln_f1']:.4f} MAT F1 {r_ho['mat_f1']:.4f} mean {r_ho['mean_f1']:.4f} "
          f"(predict {time.time() - t:.0f}s)")
    K.save_teacher(dest, name, k, ho_idx, z_ho, d["idx_dev"], z_dev, z_te,
                   meta=dict(cfg, max_len=MAX_LEN, best_dev=best, train_min=train_min, heldout=r_ho, sample=SAMPLE))
    os.remove(f"{out}/last.pt")   # keep the output small; model.pt (best) stays
    del model; gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None
"""),
]

# ============================================================================ kd2
kd2 = [
    md("""
# kd2 — Lexical / rule teacher (MAT), same folds as kd1

A sparse linear model over TF-IDF (code tokens + comment words) and **MAT-tag/comment/size features
only** (`kdlib.mat_dense`: no CWE-style features), trained once per fold on the same 2 folds as the
neural teachers. It gives the stacker a cheap, exact MAT signal; the regex flag itself is added in kd3.

**Runtime:** CPU only, roughly 10–20 min on Kaggle CPU (TF-IDF fit + 10 epochs per fold). Needs ~12 GB RAM.
"""),
    PIP,
    md("## Settings"),
    code("""
# SETTINGS
N_FOLDS  = 2
CODE_MAX = 400_000
EPOCHS   = 10
LR       = 3e-2
BS       = 512
SEED     = 0
SAMPLE   = 0      # smoke tests only (must match kd1)
"""),
    *lib_cells(("cheap/common.py",)),
    code("""
d = K.load_data(sample=SAMPLE)
folds = K.make_folds(d, N_FOLDS)
Xdev, Ydev = K.rows(d, d["idx_dev"]), d["Y"][d["idx_dev"]]
dense = lambda texts: np.array([K.mat_dense(t) for t in texts], np.float32)
D_dev = dense(Xdev)
"""),
    code("""
for k in range(N_FOLDS):
    out = K.output_dir(f"kd_teacher_lexical_fold{k}")
    tr_idx, ho_idx = d["idx_tr"][folds != k], d["idx_tr"][folds == k]
    Xtr_t, Xho_t = K.rows(d, tr_idx), K.rows(d, ho_idx)
    t = time.time()
    fz = CH.LexicalFeaturizer(code_max=CODE_MAX)
    Xtr = fz.fit_transform(Xtr_t, dense(Xtr_t)); Xho = fz.transform(Xho_t, dense(Xho_t)); Xd = fz.transform(Xdev, D_dev)
    print(f"fold {k}: features {Xtr.shape[1]:,} in {time.time() - t:.0f}s")
    W, b, log = K.train_sparse_linear(Xtr, d["Y"][tr_idx], Xd, Ydev, epochs=EPOCHS, bs=BS, lr=LR, seed=SEED,
                                      dev_texts=Xdev)
    z_ho, z_dev = K.sparse_logits(W, b, Xho), K.sparse_logits(W, b, Xd)
    r = K.eval_logits(d["Y"][ho_idx], z_ho, texts=Xho_t)
    print(f"held-out fold {k}: vuln F1 {r['vuln_f1']:.4f} MAT F1 {r['mat_f1']:.4f} mean {r['mean_f1']:.4f}")
    K.save_teacher(f"{out}/teacher_lexical_fold{k}.npz", "lexical", k, ho_idx, z_ho, d["idx_dev"], z_dev,
                   meta=dict(code_max=CODE_MAX, epochs=EPOCHS, heldout=r, sample=SAMPLE))
"""),
]

# ============================================================================ kd3
kd3 = [
    md("""
# kd3 — Calibrate, stack, gate → soft targets

1. Loads every `teacher_*.npz` from kd1/kd2 (attach those outputs as input on Kaggle).
2. **Dev features:** each fold model predicted the whole dev split, so dev gets one copy per fold.
   Combiners are fitted on these copies; this matches the single-model (half-data) logits the
   train rows have, rather than a two-model average.
3. **Candidates**, compared by cross-fitting inside dev (both copies of a dev row stay together):
   * `main` — UniXcoder + regex flag (logistic stack)
   * `full_avg` — mean of temperature-calibrated logits of all teachers
   * `full_stack` — per-task logistic regression on all calibrated logits + regex flag (MAT)
4. **Gate:** `full_*` is used only if it beats `main` by ≥ `GATE` dev mean F1.
5. The chosen combiner is refitted on all dev copies and applied to the out-of-fold train logits →
   `soft_targets.npz` (`idx` = original train rows, `z` = ensemble logits). `soft_targets_main.npz` is
   always written too, for the ablation.

**Runtime:** CPU, about 2 min.
"""),
    PIP,
    md("## Settings"),
    code("""
# SETTINGS
TEACHER_FILES = []        # [] = find every teacher_*.npz under runs/ and /kaggle/input
MAIN    = "unixcoder"
GATE    = 0.003
FORCE   = None            # None, "main", "full_avg" or "full_stack" to override the gate
N_FOLDS = 2
SAMPLE  = 0               # smoke tests only (must match kd1/kd2)
"""),
    *lib_cells(),
    code("""
OUT = K.output_dir("kd3_soft_targets")
d = K.load_data(sample=SAMPLE)
folds = K.make_folds(d, N_FOLDS)
T = K.load_teacher_files(TEACHER_FILES or K.find_files("teacher_*.npz"))
names = sorted(T, key=lambda n: (n != MAIN, n))
assert MAIN in T, f"main teacher {MAIN} missing; found {list(T)}"

ntr = len(d["idx_tr"]); pos = {r: i for i, r in enumerate(d["idx_tr"])}
OOF = {}
for n in names:
    z = np.full((ntr, 2), np.nan)
    for k, f in T[n].items():
        assert np.array_equal(f["idx_dev"], d["idx_dev"]), f"{n} fold {k}: dev rows differ (different SAMPLE?)"
        z[[pos[r] for r in f["idx_oof"]]] = f["z_oof"]
    cover = (~np.isnan(z[:, 0])).mean()
    print(f"{n}: OOF coverage {100 * cover:.2f}% of train rows, folds {sorted(T[n])}")
    assert cover == 1.0, f"{n}: some folds are missing"
    OOF[n] = z
fold_ids = sorted(set.intersection(*[set(T[n]) for n in names]))
Ydev = d["Y"][d["idx_dev"]]; Xdev = K.rows(d, d["idx_dev"]); nd = len(Ydev)
rx_dev = np.array([K.mat_tag(x) for x in Xdev], float)
# one dev copy per fold model
Zdev = {n: np.vstack([T[n][k]["z_dev"] for k in fold_ids]) for n in names}
Ycp, rx_cp, grp = np.tile(Ydev, (len(fold_ids), 1)), np.tile(rx_dev, len(fold_ids)), np.tile(np.arange(nd), len(fold_ids))
"""),
    md("## Candidates (cross-fitted inside dev)"),
    code("""
cands = {"main": ([MAIN], "stack")}
if len(names) > 1:
    cands["full_avg"] = ([n for n in names if n != "lexical"] or names, "avg")
    cands["full_stack"] = (names, "stack")
rows_ = []
for n in names:
    rows_.append(dict(candidate=f"{n} alone", **K.eval_logits(Ycp, Zdev[n], regex=rx_cp)))
for c, (ts, m) in cands.items():
    zc = K.combine_crossfit([Zdev[n] for n in ts], rx_cp, Ycp, m, groups=grp)
    rows_.append(dict(candidate=c, teachers="+".join(ts), **K.eval_logits(Ycp, zc, regex=rx_cp)))
tab = pd.DataFrame(rows_).set_index("candidate")
display(tab.round(4))

best_full = max([c for c in cands if c != "main"], key=lambda c: tab.loc[c, "mean_f1"], default=None)
gain = (tab.loc[best_full, "mean_f1"] - tab.loc["main", "mean_f1"]) if best_full else 0.0
choice = FORCE or (best_full if best_full and gain >= GATE else "main")
print(f"best full ensemble: {best_full} (gain over main {gain:+.4f}, gate {GATE}) -> using '{choice}'")
"""),
    md("## Fit on all dev copies, apply to out-of-fold train logits"),
    code("""
rx_tr = np.array([K.mat_tag(x) for x in K.rows(d, d["idx_tr"])], float)
Ytr = d["Y"][d["idx_tr"]]
summary = {"choice": choice, "gain_full_over_main": gain, "gate": GATE, "table": tab.reset_index().to_dict("records")}
for c in sorted({choice, "main"}):
    ts, m = cands[c]
    params = K.combine_fit([Zdev[n] for n in ts], rx_cp, Ycp, m)
    z_tr = K.combine_apply(params, [OOF[n] for n in ts], rx_tr).astype(np.float32)
    fname = "soft_targets.npz" if c == choice else f"soft_targets_{c}.npz"
    np.savez_compressed(f"{OUT}/{fname}", idx=d["idx_tr"], z=z_tr, teachers=np.array(ts), method=m)
    if c == choice and c == "main":
        np.savez_compressed(f"{OUT}/soft_targets_main.npz", idx=d["idx_tr"], z=z_tr, teachers=np.array(ts), method=m)
    r = K.eval_logits(Ytr, z_tr, regex=rx_tr)
    P = K.sigmoid(z_tr)
    print(f"{fname}: {c} ({m}, {'+'.join(ts)}) | OOF train F1 vuln {r['vuln_f1']:.4f} MAT {r['mat_f1']:.4f} "
          f"mean {r['mean_f1']:.4f} | share of confident targets (p<.05 or >.95): "
          f"vuln {np.mean((P[:,0]<.05)|(P[:,0]>.95)):.3f} MAT {np.mean((P[:,1]<.05)|(P[:,1]>.95)):.3f}")
    # MAT positives the ensemble disagrees with: the label-noise rows the soft term down-weights
    miss = (Ytr[:, 1] == 1) & (P[:, 1] < 0.1)
    print(f"   MAT positives with teacher p<0.1: {miss.sum()} of {Ytr[:, 1].sum()} "
          f"({100 * miss.sum() / max(Ytr[:, 1].sum(), 1):.1f}%)")
    summary[c] = {"params": params, "teachers": ts, "oof_train": r}
K.save_json(summary, f"{OUT}/stack.json")
"""),
]

# ============================================================================ kd4
kd4 = [
    md("""
# kd4 — Student S1: wide linear model (labels-only vs KD)

One sparse linear layer → 2 logits over TF-IDF + dense features, trained twice: on labels only and
with distillation from `soft_targets.npz`. MAT = max(model, regex) at prediction.

⚠ **`USE_CWE_FEATURES` needs organiser approval.** `cheap/common.py:hand_features()` is our own code,
but many of its counts check the same CWE patterns as the WeakSATD rules behind the vulnerability
label (dangerous calls, `sizeof` on a pointer, unchecked allocations, double free, `switch` without
`default`, `%n`). Run once with `True` and once with `False` so there's a fallback.

**Runtime:** CPU, ~20–40 min for both variants (CWE features add ~5 min). For official-style timing
run it on the same VM as the other students (Kaggle/Colab T4 instance; the model runs on its CPU).
"""),
    PIP,
    md("## Settings"),
    code("""
# SETTINGS
USE_CWE_FEATURES = True   # ⚠ needs organiser approval, see above; also run with False
VARIANTS = ["labels", "kd"]
ALPHA    = (0.3, 0.1)     # hard-label weight per task (vuln, MAT); 1 - alpha goes to the teacher
KD_T     = 2.0
SOFT_TARGETS = ""         # "" = find soft_targets.npz (kd3 output)
CODE_MAX = 400_000
EPOCHS, LR, BS = 10, 3e-2, 512
REPS     = 10             # official timing repetitions
INFER_BS = 4096
SEED     = 0
SAMPLE, TEST_SAMPLE = 0, 0   # smoke tests only
"""),
    *lib_cells(("cheap/common.py",)),
    code("""
STUDENT = "S1_linear" + ("_cwe" if USE_CWE_FEATURES else "")
if USE_CWE_FEATURES:
    print("⚠ USE_CWE_FEATURES=True: CWE-style hand features are in use; needs organiser approval")
d = K.load_data(sample=SAMPLE, test_sample=TEST_SAMPLE)
Xtr_t, Xdev = K.rows(d, d["idx_tr"]), K.rows(d, d["idx_dev"])
Ytr, Ydev = d["Y"][d["idx_tr"]], d["Y"][d["idx_dev"]]

def dense(texts):
    D = np.array([K.mat_dense(t) for t in texts], np.float32)
    return np.hstack([D, CH.hand_feature_matrix(texts)]) if USE_CWE_FEATURES else D

t = time.time()
fz = CH.LexicalFeaturizer(code_max=CODE_MAX)
Xtr = fz.fit_transform(Xtr_t, dense(Xtr_t)); Xd = fz.transform(Xdev, dense(Xdev))
print(f"features {Xtr.shape[1]:,} in {time.time() - t:.0f}s")
t = time.time(); Xte = fz.transform(d["Xte"], dense(d["Xte"])); prep_s = time.time() - t
print(f"test featurisation (preprocessing, reported separately) {prep_s:.1f}s")

st_path = SOFT_TARGETS or (K.find_files("soft_targets.npz") or [None])[0]
Ztr = None
if "kd" in VARIANTS:
    assert st_path, "no soft_targets.npz found (run kd3 or set SOFT_TARGETS)"
    st = np.load(st_path); full = dict(zip(st["idx"].tolist(), st["z"]))
    Ztr = np.array([full.get(i, (np.nan, np.nan)) for i in d["idx_tr"]], np.float32)
    print(f"soft targets {st_path}: cover {100 * (~np.isnan(Ztr[:, 0])).mean():.1f}% of train rows")
"""),
    code("""
import torch
for variant in VARIANTS:
    out = K.output_dir(f"kd_student_{STUDENT}_{variant}_seed{SEED}")
    print(f"\\n== {STUDENT} / {variant} ==")
    W, b, log = K.train_sparse_linear(Xtr, Ytr, Xd, Ydev, Ztr=Ztr if variant == "kd" else None, alpha=ALPHA, T=KD_T,
                                      epochs=EPOCHS, bs=BS, lr=LR, seed=SEED, dev_texts=Xdev)
    Pdev = K.regex_or(K.sigmoid(K.sparse_logits(W, b, Xd)), Xdev)
    thr = K.best_thresholds(Ydev, Pdev)
    batches = [Xte[s:s + INFER_BS] for s in range(0, Xte.shape[0], INFER_BS)]
    predict_batch = lambda X: torch.sigmoid(K.csr_to_torch(X) @ W + b).numpy()
    Pte, runtime, gflops_prof = CH.timed_predict(predict_batch, batches, reps=REPS)
    gflops = max(gflops_prof, 2 * 2 * Xte.nnz / 1e9)   # the profiler counts 0 FLOPs for sparse matmul
    Pte = K.regex_or(Pte, d["Xte"])
    res_te = K.scores(d["Yte"], Pte, thr)
    display(K.score_table(res_te))
    tm = {"runtime_s": runtime, "gflops": gflops, "preprocessing_s": prep_s}
    torch.save({"W": W, "b": b, "thresholds": thr}, f"{out}/model.pt")
    K.save_student_result(out, student=STUDENT, variant=variant, seed=SEED,
                          config=dict(alpha=ALPHA, T=KD_T, cwe=USE_CWE_FEATURES, soft_targets=st_path),
                          dev_probs=Pdev, dev_labels=Ydev, thresholds=thr, test_scores=res_te,
                          timing={"dynamic": dict(tm), "max": dict(tm)})
"""),
]

# ============================================================================ kd5
kd5 = [
    md("""
# kd5 — Student S2: hybrid wide-and-deep (labels-only vs KD)

`hybrid/` (CodeBERTa-small truncated to `LAYERS` + TF-IDF wide branch), trained with
`--soft_targets` for the KD variant (the deep-only auxiliary loss is distilled too). MAT = max(model,
regex). Both variants are timed with dynamic and max-512 padding (`hybrid/evaluate.py`).

**Runtime (T4, est.):** ~60–80 min training per variant with 4 layers, plus ~5 min for the two timing
runs, so ~2.5 h for both variants.
"""),
    GPU, PIP,
    md("## Settings"),
    code("""
# SETTINGS
ENCODER  = "huggingface/CodeBERTa-small-v1"
LAYERS   = 4
MAX_LEN  = 512
EPOCHS   = 3
BS       = 32
VARIANTS = ["labels", "kd"]
ALPHA    = (0.3, 0.1)
KD_T     = 2.0
SOFT_TARGETS = ""         # "" = find soft_targets.npz (kd3 output)
EXTRA    = ""             # any other hybrid/train.py flag
REPS     = 10
SEED     = 0
SAMPLE, TEST_SAMPLE = 0, 0   # smoke tests only
"""),
    *lib_cells(("hybrid/model.py", "hybrid/train.py", "hybrid/evaluate.py")),
    code("""
import subprocess, shlex
def run(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    assert p.wait() == 0, f"failed: {cmd}"

STUDENT = f"S2_hybrid_L{LAYERS}_len{MAX_LEN}"
st_path = SOFT_TARGETS or (K.find_files("soft_targets.npz") or [None])[0]
assert "kd" not in VARIANTS or st_path, "no soft_targets.npz found (run kd3 or set SOFT_TARGETS)"
print("soft targets:", st_path)
"""),
    code("""
for variant in VARIANTS:
    out = K.output_dir(f"kd_student_{STUDENT}_{variant}_seed{SEED}")
    kd = f"--soft_targets {st_path} --alpha_vuln {ALPHA[0]} --alpha_mat {ALPHA[1]} --kd_T {KD_T}" if variant == "kd" else ""
    smoke = f"--sample {SAMPLE} --test_sample {TEST_SAMPLE}" if SAMPLE else ""
    run(f"{sys.executable} hybrid/train.py --out {out} --encoder {ENCODER} --layers {LAYERS} --max_len {MAX_LEN} "
        f"--epochs {EPOCHS} --bs {BS} --seed {SEED} {kd} {smoke} {EXTRA}")
    for padding in ["dynamic", "max"]:
        ts = f"--test_sample {TEST_SAMPLE}" if TEST_SAMPLE else ""
        run(f"{sys.executable} hybrid/evaluate.py --run {out} --padding {padding} --reps {REPS} {ts}")
    dev_type = "cuda" if os.path.exists(f"{out}/eval_dynamic_cuda.json") else "cpu"
    ev = {p: json.load(open(f"{out}/eval_{p}_{dev_type}.json")) for p in ["dynamic", "max"]}
    r = json.load(open(f"{out}/results.json"))
    K.save_student_result(out, student=STUDENT, variant=variant, seed=SEED,
                          config=dict(r["args"]), dev_probs=np.load(f"{out}/dev_probs.npy"),
                          dev_labels=np.load(f"{out}/dev_labels.npy"), thresholds=r["thresholds"],
                          test_scores={k: {m: v for m, v in s.items()} for k, s in ev["dynamic"]["f1"].items()},
                          timing={p: {"runtime_s": ev[p]["runtime_s"], "gflops": ev[p]["gflops"],
                                      "preprocessing_s": ev[p]["tfidf_s"]} for p in ev})
"""),
]

# ============================================================================ kd6
kd6 = [
    md("""
# kd6 — Students S3/S4: truncated CodeT5-small + domain tokenizer (labels-only vs KD)

* Encoder: CodeT5-small, first `LAYERS` of 6 blocks, mean pooling + MLP head (same head as before).
* Optional `INIT_CKPT`: start from the **fine-tuned** CodeT5-small (`codet5_small_len512/model.pt`):
  its bottom `LAYERS` blocks, embeddings and head. Otherwise starts from the pretrained model.
* `DOMAIN_TOK`: 32k byte-level BPE trained on the train portion + Fast Vocabulary Transfer
  (~11% fewer tokens); inputs are whitespace-normalised, at inference too.
* **S3** = `MAX_LEN 512`; **S4** = the same notebook with `MAX_LEN 256`.
* Both variants are timed on the public test with dynamic and max-length padding.

**Runtime (T4, est.):** 4 of 6 layers and ~11% fewer tokens → ~60–65 min per variant for 5 epochs
(CodeT5-small full: 100 min), +~3 min timing. ~2.2 h for both variants; S4 roughly 15–25% less.
"""),
    GPU, PIP,
    md("## Settings"),
    code("""
# SETTINGS
MODEL_ID  = "Salesforce/codet5-small"
INIT_CKPT = ""        # optional: fine-tuned codet5_small_len512/model.pt ("" = pretrained weights)
LAYERS    = 4
DOMAIN_TOK = True
NEW_VOCAB, MIN_FREQ = 32000, 2
MAX_LEN   = 512       # S4: 256
VARIANTS  = ["labels", "kd"]
ALPHA     = (0.3, 0.1)
KD_T      = 2.0
SOFT_TARGETS = ""     # "" = find soft_targets.npz (kd3 output)
EPOCHS, BS, MICRO_BS = 5, 32, 32
LR, EMB_LR, HEAD_LR = 1e-4, 5e-4, 1e-3
EVALS_PER_EPOCH = 4
BENCH_BS, REPS = 64, 10
SEED      = 0
SAMPLE, TEST_SAMPLE, MAX_STEPS = 0, 0, 0   # smoke tests only
"""),
    *lib_cells(),
    code("""
import torch, torch.nn as nn
device, amp = K.setup(SEED)
STUDENT = f"S{3 if MAX_LEN >= 512 else 4}_codet5s_L{LAYERS}_len{MAX_LEN}" + ("_domtok" if DOMAIN_TOK else "")
d = K.load_data(sample=SAMPLE, test_sample=TEST_SAMPLE, normalize=DOMAIN_TOK)
Xtr, Xdev = K.rows(d, d["idx_tr"]), K.rows(d, d["idx_dev"])
Ytr, Ydev = d["Y"][d["idx_tr"]], d["Y"][d["idx_dev"]]

base = K.output_dir(f"kd_student_{STUDENT}")
if DOMAIN_TOK:
    tok_dir = f"{base}/tokenizer"
    if os.path.exists(f"{tok_dir}/tokenizer.json"):
        tok = K.load_tok(tok_dir)
    else:
        t = time.time(); tok = K.train_domain_tokenizer(Xtr, NEW_VOCAB, MIN_FREQ, MAX_LEN); tok.save_pretrained(tok_dir)
        print(f"trained tokenizer, vocab {len(tok)} in {time.time() - t:.0f}s")
else:
    tok = K.load_tok(MODEL_ID)
t = time.time()
S_tr, S_dev = K.pretokenize(tok, Xtr, MAX_LEN), K.pretokenize(tok, Xdev, MAX_LEN)
L = np.array([len(s) for s in S_dev])
print(f"tokenised in {time.time() - t:.0f}s | dev mean {L.mean():.1f} tokens, {100 * (L >= MAX_LEN).mean():.2f}% truncated")

st_path = SOFT_TARGETS or (K.find_files("soft_targets.npz") or [None])[0]
Ztr = None
if "kd" in VARIANTS:
    assert st_path, "no soft_targets.npz found (run kd3 or set SOFT_TARGETS)"
    st = np.load(st_path); full = dict(zip(st["idx"].tolist(), st["z"]))
    Ztr = np.array([full.get(i, (np.nan, np.nan)) for i in d["idx_tr"]], np.float32)
    print(f"soft targets {st_path}: cover {100 * (~np.isnan(Ztr[:, 0])).mean():.1f}% of train rows")

def build_student():
    model = K.make_classifier(K.build_encoder(MODEL_ID))
    if INIT_CKPT:
        model.load_state_dict(torch.load(INIT_CKPT, map_location="cpu")); print("init from", INIT_CKPT)
    K.truncate_layers(model.encoder, LAYERS)
    if DOMAIN_TOK:
        old = model.encoder.get_input_embeddings().weight.data.clone()
        W = K.fvt_embeddings(old, K.codet5_bpe(MODEL_ID), tok)
        emb = nn.Embedding(W.shape[0], W.shape[1]); emb.weight.data.copy_(W)
        model.encoder.set_input_embeddings(emb); model.encoder.config.vocab_size = W.shape[0]
    print(f"student: {K.n_layers(model.encoder)} layers, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    return model.to(device)
"""),
    code("""
for variant in VARIANTS:
    out = K.output_dir(f"kd_student_{STUDENT}_{variant}_seed{SEED}")
    print(f"\\n== {STUDENT} / {variant} ==")
    K.set_seed(SEED)
    model = build_student()
    K.restore_last(out)
    K.train_classifier(model, S_tr, Ytr, S_dev, Ydev, tok.pad_token_id, device, amp, out, epochs=EPOCHS, bs=BS,
                       micro_bs=MICRO_BS, lr=LR, head_lr=HEAD_LR, emb_lr=EMB_LR if DOMAIN_TOK else None,
                       evals_per_epoch=EVALS_PER_EPOCH, seed=SEED, Ztr=Ztr if variant == "kd" else None,
                       alpha=ALPHA, T=KD_T, max_steps=MAX_STEPS)
    Pdev = K.regex_or(K.sigmoid(K.predict_logits(model, S_dev, tok.pad_token_id, device, amp)), Xdev)
    thr = K.best_thresholds(Ydev, Pdev)
    timing, Pte = {}, None
    for padding in ["dynamic", "max"]:
        P, rt, gf = K.benchmark_classifier(model, tok, d["Xte"], MAX_LEN, device, amp, padding, BENCH_BS, REPS)
        timing[padding] = {"runtime_s": rt, "gflops": gf}
        Pte = P if Pte is None else Pte
        print(f"{padding:7s} padding: runtime {rt:.1f}s, {gf:,.0f} GFLOPs")
    Pte = K.regex_or(Pte, d["Xte"])            # string check, outside the timed region like tokenisation
    res_te = K.scores(d["Yte"], Pte, thr)
    display(K.score_table(res_te))
    # export: encoder/, tokenizer/, head.pt, meta.json
    model.encoder.save_pretrained(f"{out}/encoder"); tok.save_pretrained(f"{out}/tokenizer")
    torch.save(model.head.state_dict(), f"{out}/head.pt")
    if os.path.exists(f"{out}/last.pt"):
        os.remove(f"{out}/last.pt")
    K.save_student_result(out, student=STUDENT, variant=variant, seed=SEED,
                          config=dict(model_id=MODEL_ID, init_ckpt=INIT_CKPT, layers=LAYERS, domain_tok=DOMAIN_TOK,
                                      max_len=MAX_LEN, alpha=ALPHA, T=KD_T, soft_targets=st_path, epochs=EPOCHS,
                                      normalize_whitespace=DOMAIN_TOK, regex_or=True),
                          dev_probs=Pdev, dev_labels=Ydev, thresholds=thr, test_scores=res_te, timing=timing)
    del model; gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None
"""),
]

# ============================================================================ kd7
kd7 = [
    md("""
# kd7 — Compare students and decide

Reads every `student_result.json` (kd4/kd5/kd6 outputs; attach them on Kaggle). For each student:
* **Does KD help?** Paired bootstrap of dev mean F1, KD − labels-only, same seed.
* **Is it stable?** Mean ± std over seeds (run the best two students with SEED 0, 1, 2).
* **Does it win?** Composite score on the public test with dynamic **and** max-512 padding, and the
  hidden-test projection (2× runtime and FLOPs).

A student is accepted only if KD beats labels-only (bootstrap p < 0.05) and its composite score
beats CodeT5-small's 0.9248 under both padding regimes.

**Runtime:** CPU, < 2 min.
"""),
    PIP,
    md("## Settings"),
    code("""
# SETTINGS
RESULT_FILES = []        # [] = find every student_result.json
REFERENCE_SCORE = 0.9248 # CodeT5-small, public test, dynamic padding (RESULTS.md)
P_MAX = 0.05
N_BOOT = 2000
"""),
    *lib_cells(),
    code("""
R = []
for p in RESULT_FILES or K.find_files("student_result.json"):
    r = json.load(open(p)); r["dir"] = os.path.dirname(p); R.append(r)
print(len(R), "results")
tab = pd.DataFrame([{
    "student": r["student"], "variant": r["variant"], "seed": r["seed"],
    "dev_f1": r["dev"]["Average"]["f1"], "test_f1": r["test"]["Average"]["f1"],
    "test_vuln": r["test"]["Vulnerability"]["f1"], "test_mat": r["test"]["MAT"]["f1"],
    "rt_dyn": r["timing"]["dynamic"]["runtime_s"], "gflops_dyn": r["timing"]["dynamic"]["gflops"],
    "score_dyn": r["timing"]["dynamic"]["score"], "score_max": r["timing"]["max"]["score"],
    "score_hidden_dyn": r["timing"]["dynamic"]["score_hidden_2x"]} for r in R])
display(tab.sort_values(["student", "variant", "seed"]).round(4))
"""),
    md("## KD vs labels-only (paired bootstrap on dev)"),
    code("""
by = {(r["student"], r["variant"], r["seed"]): r for r in R}
rows_ = []
for (s, v, seed), r in by.items():
    if v != "kd" or (s, "labels", seed) not in by:
        continue
    a, b = r, by[(s, "labels", seed)]
    Y = np.load(f"{a['dir']}/dev_labels.npy")
    assert np.array_equal(Y, np.load(f"{b['dir']}/dev_labels.npy")), "dev splits differ"
    bs = K.paired_bootstrap(Y, np.load(f"{a['dir']}/dev_probs.npy"), a["thresholds"],
                            np.load(f"{b['dir']}/dev_probs.npy"), b["thresholds"], n=N_BOOT)
    rows_.append(dict(student=s, seed=seed, dev_gain=bs["diff"], ci_lo=bs["ci95"][0], ci_hi=bs["ci95"][1],
                      p_not_better=bs["p_not_better"],
                      test_gain=a["test"]["Average"]["f1"] - b["test"]["Average"]["f1"]))
kd_tab = pd.DataFrame(rows_)
display(kd_tab.round(4) if len(kd_tab) else "no KD/labels pairs yet")
"""),
    md("## Decision"),
    code("""
agg = tab[tab.variant == "kd"].groupby("student").agg(
    seeds=("seed", "nunique"), test_f1=("test_f1", "mean"), test_f1_std=("test_f1", "std"),
    score_dyn=("score_dyn", "mean"), score_max=("score_max", "mean"), score_hidden=("score_hidden_dyn", "mean"))
if len(kd_tab):
    kdp = kd_tab.groupby("student").agg(kd_helps_p=("p_not_better", "max"), dev_gain=("dev_gain", "mean"))
    agg = agg.join(kdp)
agg["kd_helps"] = agg.get("kd_helps_p", pd.Series(1.0, index=agg.index)) < P_MAX
agg["beats_ref_both_paddings"] = (agg.score_dyn > REFERENCE_SCORE) & (agg.score_max > REFERENCE_SCORE)
agg["accepted"] = agg.kd_helps & agg.beats_ref_both_paddings
display(agg.sort_values("score_dyn", ascending=False).round(4))
acc = agg[agg.accepted]
print("ACCEPTED:", acc.sort_values("score_dyn", ascending=False).index.tolist() or "none yet")
K.save_json({"table": agg.reset_index().to_dict("records")}, f"{K.output_dir('kd7_compare')}/decision.json")
"""),
]

if __name__ == "__main__":
    save("kd0_ensemble_gate.ipynb", kd0)
    save("kd1_teacher_crossfit.ipynb", kd1)
    save("kd2_lexical_teacher.ipynb", kd2)
    save("kd3_stack_soft_targets.ipynb", kd3)
    save("kd4_student_s1_linear.ipynb", kd4)
    save("kd5_student_s2_hybrid.ipynb", kd5)
    save("kd6_student_s3_codet5.ipynb", kd6)
    save("kd7_compare_students.ipynb", kd7)
