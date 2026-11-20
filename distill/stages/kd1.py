"""kd1: generated from the kd1 notebook by distill/make_notebooks.py. Do not edit.
Run by kd_all; settings can be overridden with KD_SETTINGS="{...}"."""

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

import torch
device, amp = K.setup(SEED)
d = K.load_data(sample=SAMPLE)
folds = K.make_folds(d, N_FOLDS)
Xdev, Ydev = K.rows(d, d["idx_dev"]), d["Y"][d["idx_dev"]]

for name, k in JOBS:
    cfg = TEACHERS[name]
    out = K.output_dir(f"kd_teacher_{name}_fold{k}")
    dest = f"{out}/teacher_{name}_fold{k}.npz"
    done = [p for p in K.find_files(f"teacher_{name}_fold{k}.npz")]
    if done:
        print(f"== {name} fold {k}: already done ({done[0]}), skipping"); continue
    print(f"\n== {name} fold {k}: train on folds != {k}, predict fold {k} ==")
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
