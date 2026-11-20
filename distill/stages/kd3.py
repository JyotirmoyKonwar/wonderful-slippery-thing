"""kd3: generated from the kd3 notebook by distill/make_notebooks.py. Do not edit.
Run by kd_all; settings can be overridden with KD_SETTINGS="{...}"."""

# SETTINGS
TEACHER_FILES = []        # [] = find every teacher_*.npz under runs/ and /kaggle/input
MAIN    = "unixcoder"
GATE    = 0.003
FORCE   = None            # None, "main", "full_avg" or "full_stack" to override the gate
N_FOLDS = 2
SAMPLE  = 0               # smoke tests only (must match kd1/kd2)

import os, ast as _ast
for _k, _v in _ast.literal_eval(os.environ.get("KD_SETTINGS") or "{}").items():
    assert _k in globals(), f"unknown setting {_k!r}"
    globals()[_k] = _v
    print(f"setting {_k} = {_v!r}")

import os
os.makedirs('distill', exist_ok=True)

import sys, json, time, gc, importlib
sys.path.insert(0, "distill")
import numpy as np, pandas as pd
import kdlib as K
importlib.reload(K)
try:
    display
except NameError:
    display = print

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
