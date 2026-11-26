"""Score a trained hybrid run the way the official notebook does (F1, runtime, GFLOPs,
composite score), on the public test split.

    python hybrid/evaluate.py --run runs/codeberta6 [--padding dynamic|max] [--reps 10]

--padding max      pads every input to max_len, like the official baseline notebook.
--padding dynamic  sorts by length and pads per batch (our intended submission inference).

Timing follows the official procedure: profiler + `reps` forward passes per batch inside the
timed region, averaged over reps. Runtime is only comparable to the leaderboard on a Colab T4.
TF-IDF vectorisation is preprocessing and is timed separately (reported, not in `runtime`).
"""

import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from model import HybridModel, csr_to_torch  # noqa: E402
from train import regex_or, scores  # noqa: E402

MAX_RUNTIME, MAX_GFLOPS = 1000, 3_000_000


def composite(f1, runtime, gflops):
    return (0.6 * f1 + 0.2 * max((MAX_RUNTIME - runtime) / MAX_RUNTIME, 0)
            + 0.2 * max((MAX_GFLOPS - gflops) / MAX_GFLOPS, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--padding", choices=["dynamic", "max"], default="dynamic")
    ap.add_argument("--bs", type=int, default=600)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--test_sample", type=int, default=0)
    # Only used when the run has neither results.json nor config.json (older, stopped runs).
    ap.add_argument("--encoder", default="huggingface/CodeBERTa-small-v1")
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=512)
    a = ap.parse_args()

    # Works for finished runs and for runs stopped mid-training: the best dev checkpoint
    # (model.pt) and its thresholds (best.json) are saved at every improvement.
    targs = {"encoder": a.encoder, "layers": a.layers, "max_len": a.max_len}
    for name in ["results.json", "config.json"]:
        path = os.path.join(a.run, name)
        if os.path.exists(path):
            targs = json.load(open(path))["args"]
            break
    else:
        print(f"no results.json/config.json in run; using CLI settings {targs}")
    best = json.load(open(os.path.join(a.run, "best.json")))
    thr = best["thresholds"]
    print(f"checkpoint from step {best['step']}, dev mean F1 {best['dev']['Average']['f1']:.4f}, "
          f"thresholds {thr}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = load_dataset("NLBSE/nlbse27-code-comment-classification")["test"]
    X = list(ds["Function"]); Y = np.array(ds["Label"], dtype=np.int8)
    if a.test_sample:
        keep = np.random.default_rng(1).choice(len(X), a.test_sample, replace=False)
        X = [X[i] for i in keep]; Y = Y[keep]

    lex = joblib.load(os.path.join(a.run, "lexical.joblib"))
    tok = AutoTokenizer.from_pretrained(a.run)
    model = HybridModel(targs["encoder"], lex.dim, targs["layers"])
    model.load_state_dict(torch.load(os.path.join(a.run, "model.pt"), map_location="cpu"))
    model.to(device).eval()

    t = time.time()
    W = lex.transform(X)
    t_lex = time.time() - t

    order = (np.argsort(-np.array([len(x) for x in X]), kind="stable")
             if a.padding == "dynamic" else np.arange(len(X)))
    probs = np.zeros((len(X), 2), dtype=np.float32)
    total_time, total_flops = 0.0, 0.0
    amp = device.type == "cuda"
    for s in range(0, len(X), a.bs):
        ids = order[s:s + a.bs]
        enc = tok([X[i] for i in ids], truncation=True, max_length=targs["max_len"],
                  padding="max_length" if a.padding == "max" else True, return_tensors="pt")
        ii, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        wx = csr_to_torch(W[ids], device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        begin = time.time()
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=amp):
            with torch.profiler.profile(with_flops=True) as p:
                for _ in range(a.reps):
                    logits, _ = model(ii, am, wx)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_time += time.time() - begin
        total_flops += sum(k.flops for k in p.key_averages()) / 1e9
        probs[ids] = torch.sigmoid(logits.float()).cpu().numpy()

    runtime, gflops_profiler = total_time / a.reps, total_flops / a.reps
    # The torch profiler counts 0 FLOPs for the sparse wide-branch matmul: add it by hand
    # (one multiply-add per non-zero per output). Like kd4, the score uses the larger total.
    gflops_wide = 2 * 2 * W.nnz / 1e9
    gflops = gflops_profiler + gflops_wide
    if targs.get("regex_or", 0):
        probs = regex_or(probs, X)  # string check outside the timed region, like tokenisation
    res = scores(Y, probs, thr)
    f1 = res["Average"]["f1"]
    out = {"padding": a.padding, "device": str(device), "n": len(X), "f1": res,
           "runtime_s": runtime, "gflops": gflops, "gflops_profiler": gflops_profiler,
           "gflops_wide_analytic": gflops_wide, "tfidf_s": t_lex, "regex_or_outside_model": bool(targs.get("regex_or", 0)),
           "score": composite(f1, runtime, gflops)}
    json.dump(out, open(os.path.join(a.run, f"eval_{a.padding}_{device.type}.json"), "w"), indent=2)
    for k, m in res.items():
        print(f"{k:14s} P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f}")
    print(f"runtime {runtime:.2f}s  GFLOPs {gflops:,.0f} (profiler {gflops_profiler:,.0f} + sparse {gflops_wide:,.2f})"
          f"  (tf-idf {t_lex:.1f}s, not timed)  on {device}")
    print(f"composite score {out['score']:.4f}")


if __name__ == "__main__":
    main()
