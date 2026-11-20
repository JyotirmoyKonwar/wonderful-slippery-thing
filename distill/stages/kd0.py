"""kd0: generated from the kd0 notebook by distill/make_notebooks.py. Do not edit.
Run by kd_all; settings can be overridden with KD_SETTINGS="{...}"."""

# SETTINGS
UNIX_CKPT = ""   # path to unixcoder_base_len512/model.pt; "" = search runs/ and /kaggle/input
T5S_CKPT  = ""   # path to codet5_small_len512/model.pt;   "" = search
UNIX_ID, T5S_ID = "microsoft/unixcoder-base", "Salesforce/codet5-small"
MAX_LEN   = 512
GATE      = 0.003
SAMPLE    = 0       # smoke tests only
RANDOM_INIT_OK = False   # smoke tests only: use untrained weights when no checkpoint is found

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

device, amp = K.setup(0)
OUT = K.output_dir("kd0_ensemble_gate")
d = K.load_data(sample=SAMPLE)
Xdev, Ydev = K.rows(d, d["idx_dev"]), d["Y"][d["idx_dev"]]
regex = np.array([K.mat_tag(x) for x in Xdev], float)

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
