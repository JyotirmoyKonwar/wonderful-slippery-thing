"""kd5: generated from the kd5 notebook by distill/make_notebooks.py. Do not edit.
Run by kd_all; settings can be overridden with KD_SETTINGS="{...}"."""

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
SKIP_DONE = True          # skip variants that already have a student_result.json
SAMPLE, TEST_SAMPLE = 0, 0   # smoke tests only

import os, ast as _ast
for _k, _v in _ast.literal_eval(os.environ.get("KD_SETTINGS") or "{}").items():
    assert _k in globals(), f"unknown setting {_k!r}"
    globals()[_k] = _v
    print(f"setting {_k} = {_v!r}")

import os
os.makedirs('distill', exist_ok=True)
os.makedirs('hybrid', exist_ok=True)

import sys, json, time, gc, importlib
sys.path.insert(0, "distill")
import numpy as np, pandas as pd
import kdlib as K
importlib.reload(K)
try:
    display
except NameError:
    display = print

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

for variant in VARIANTS:
    if SKIP_DONE and K.find_done(f"kd_student_{STUDENT}_{variant}_seed{SEED}", "student_result.json"):
        print(f"== {STUDENT} / {variant}: already done, skipping"); continue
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
