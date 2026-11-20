"""kd7: generated from the kd7 notebook by distill/make_notebooks.py. Do not edit.
Run by kd_all; settings can be overridden with KD_SETTINGS="{...}"."""

# SETTINGS
RESULT_FILES = []        # [] = find every student_result.json
REFERENCE_SCORE = 0.9248 # CodeT5-small, public test, dynamic padding (RESULTS.md)
P_MAX = 0.05
N_BOOT = 2000
OUT_NAME = "kd7_compare" # kd_bench_t4 uses "kd7_compare_t4"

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

R = []
for p in RESULT_FILES or [f for f in K.find_files("student_result.json") if "/kd_bench_t4_" not in f]:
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
K.save_json({"table": agg.reset_index().to_dict("records")}, f"{K.output_dir(OUT_NAME)}/decision.json")
