"""kd4: generated from the kd4 notebook by distill/make_notebooks.py. Do not edit.
Run by kd_all; settings can be overridden with KD_SETTINGS="{...}"."""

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
SKIP_DONE = True          # skip variants that already have a student_result.json
SAMPLE, TEST_SAMPLE = 0, 0   # smoke tests only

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

import torch, joblib
for variant in VARIANTS:
    if SKIP_DONE and K.find_done(f"kd_student_{STUDENT}_{variant}_seed{SEED}", "student_result.json"):
        print(f"== {STUDENT} / {variant}: already done, skipping"); continue
    out = K.output_dir(f"kd_student_{STUDENT}_{variant}_seed{SEED}")
    print(f"\n== {STUDENT} / {variant} ==")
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
    joblib.dump(fz, f"{out}/featurizer.joblib")   # for re-timing on the T4 (kd_bench_t4)
    K.save_student_result(out, student=STUDENT, variant=variant, seed=SEED,
                          config=dict(alpha=ALPHA, T=KD_T, cwe=USE_CWE_FEATURES, soft_targets=st_path,
                                      code_max=CODE_MAX, infer_bs=INFER_BS),
                          dev_probs=Pdev, dev_labels=Ydev, thresholds=thr, test_scores=res_te,
                          timing={"dynamic": dict(tm), "max": dict(tm)})
