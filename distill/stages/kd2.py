"""kd2: generated from the kd2 notebook by distill/make_notebooks.py. Do not edit.
Run by kd_all; settings can be overridden with KD_SETTINGS="{...}"."""

# SETTINGS
N_FOLDS  = 2
CODE_MAX = 400_000
EPOCHS   = 10
LR       = 3e-2
BS       = 512
SEED     = 0
SKIP_DONE = True  # skip folds whose teacher file already exists
SAMPLE   = 0      # smoke tests only (must match kd1)

import os, ast as _ast
for _k, _v in _ast.literal_eval(os.environ.get("KD_SETTINGS") or "{}").items():
    assert _k in globals(), f"unknown setting {_k!r}"
    globals()[_k] = _v
    print(f"setting {_k} = {_v!r}")

import os
os.makedirs('cheap', exist_ok=True)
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
sys.path.insert(0, "cheap")
import common as CH   # cheap/common.py: LexicalFeaturizer, CWE-style hand features
importlib.reload(CH)

d = K.load_data(sample=SAMPLE)
folds = K.make_folds(d, N_FOLDS)
Xdev, Ydev = K.rows(d, d["idx_dev"]), d["Y"][d["idx_dev"]]
dense = lambda texts: np.array([K.mat_dense(t) for t in texts], np.float32)
D_dev = dense(Xdev)

for k in range(N_FOLDS):
    if SKIP_DONE and K.find_done(f"kd_teacher_lexical_fold{k}", f"teacher_lexical_fold{k}.npz"):
        print(f"fold {k}: already done, skipping"); continue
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
