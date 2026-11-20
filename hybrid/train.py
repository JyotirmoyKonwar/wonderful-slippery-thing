"""Train the hybrid wide-and-deep model.

Example (Colab T4):
    python hybrid/train.py --out runs/codeberta6 --epochs 3 --bs 32
Smoke test (CPU):
    python hybrid/train.py --out runs/smoke --sample 2000 --test_sample 1000 --epochs 1 --max_len 128

Selection discipline: a jointly stratified 10% dev split is carved from train (same seed
as probes/lexical_knn_probe.py). Checkpoints and per-task thresholds are chosen on dev;
the public test split is scored once at the end with those thresholds.
"""

import argparse
import json
import math
import os
import random
import sys
import time

import joblib
import numpy as np
import torch
import torch.nn.functional as F
import re
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, os.path.dirname(__file__))
from model import HybridModel, LexicalFeatures, comments, csr_to_torch  # noqa: E402

TASKS = ["Vulnerability", "MAT"]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="huggingface/CodeBERTa-small-v1")
    ap.add_argument("--layers", type=int, default=0, help="truncate encoder to N layers (0 = all)")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5, help="encoder learning rate")
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--wide_lr", type=float, default=2e-3)
    ap.add_argument("--wide_wd", type=float, default=1e-6, help="L2 on the wide weights")
    ap.add_argument("--wide_drop", type=float, default=0.3, help="per-sample wide-branch dropout")
    ap.add_argument("--aux", type=float, default=0.5, help="weight of deep-only auxiliary loss")
    ap.add_argument("--mat_pos_weight", type=float, default=1.0)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--evals_per_epoch", type=int, default=4)
    ap.add_argument("--code_max", type=int, default=200_000)
    ap.add_argument("--comment_max", type=int, default=50_000)
    ap.add_argument("--char_max", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0, help="subsample train (smoke tests)")
    ap.add_argument("--test_sample", type=int, default=0)
    ap.add_argument("--dev_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    # teacher-ensemble distillation (DISTILLATION_PLAN.md); off unless --soft_targets is given
    ap.add_argument("--soft_targets", default="", help="npz with idx (original train rows) and z (teacher logits)")
    ap.add_argument("--alpha_vuln", type=float, default=0.3, help="weight of the hard-label loss, vuln")
    ap.add_argument("--alpha_mat", type=float, default=0.1, help="weight of the hard-label loss, MAT")
    ap.add_argument("--kd_T", type=float, default=2.0, help="distillation temperature")
    ap.add_argument("--regex_or", type=int, default=1, help="MAT prob = max(model, TODO/FIXME/XXX/HACK regex)")
    return ap.parse_args()


MAT_TAG_RE = re.compile(r"\b(todo|fixme|xxx|hack)\b", re.I)


def regex_or(P, texts):
    """The tag regex has precision 1.000 on MAT, so MAT prob = max(model, regex)."""
    P = P.copy()
    P[:, 1] = np.maximum(P[:, 1], [float(bool(MAT_TAG_RE.search(comments(t)))) for t in texts])
    return P


def kd_loss(z, y, zt, alpha, T, pos_weight):
    """Per-task Bernoulli KD; rows with a NaN teacher logit get the hard loss only."""
    hard = F.binary_cross_entropy_with_logits(z, y, pos_weight=pos_weight, reduction="none")
    if zt is None:
        return hard.mean()
    ok = ~torch.isnan(zt)
    a = torch.where(ok, alpha.expand_as(hard), torch.ones_like(hard))
    soft = F.binary_cross_entropy_with_logits(z / T, torch.sigmoid(torch.nan_to_num(zt) / T),
                                              reduction="none") * T * T
    return (a * hard + (1 - a) * soft).mean()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def length_grouped_batches(lengths, bs, rng, mega=50):
    """Shuffle, then sort within mega-batches by length so padding stays small."""
    idx = rng.permutation(len(lengths))
    batches = []
    for s in range(0, len(idx), bs * mega):
        chunk = idx[s:s + bs * mega]
        chunk = chunk[np.argsort(-lengths[chunk], kind="stable")]
        batches += [chunk[i:i + bs] for i in range(0, len(chunk), bs)]
    rng.shuffle(batches)
    return batches


def sorted_batches(lengths, bs):
    order = np.argsort(-lengths, kind="stable")
    return [order[i:i + bs] for i in range(0, len(order), bs)]


class Batcher:
    def __init__(self, texts, W, Y, tok, max_len, device, Z=None):
        self.texts, self.W, self.Y, self.tok, self.max_len, self.device = texts, W, Y, tok, max_len, device
        self.Z = Z

    def __call__(self, ids):
        enc = self.tok([self.texts[i] for i in ids], truncation=True, max_length=self.max_len,
                       padding=True, return_tensors="pt")
        return (enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device),
                csr_to_torch(self.W[ids], self.device),
                torch.from_numpy(self.Y[ids].astype(np.float32)).to(self.device))

    def teacher(self, ids):
        return None if self.Z is None else torch.from_numpy(self.Z[ids]).to(self.device)


@torch.no_grad()
def predict(model, batcher, lengths, bs, amp_dtype):
    model.eval()
    probs = np.zeros((len(lengths), 2), dtype=np.float32)
    for ids in sorted_batches(lengths, bs):
        ii, am, wx, _ = batcher(ids)
        with torch.autocast(device_type=ii.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, _ = model(ii, am, wx)
        probs[ids] = torch.sigmoid(logits.float()).cpu().numpy()
    model.train()
    return probs


def best_thresholds(Y, P):
    grid = np.linspace(0.05, 0.95, 91)
    out = []
    for j in range(Y.shape[1]):
        f1s = [f1_score(Y[:, j], P[:, j] >= t, zero_division=0) for t in grid]
        out.append(round(float(grid[int(np.argmax(f1s))]), 2))
    return out


def scores(Y, P, thr):
    res = {}
    for j, t in enumerate(TASKS):
        p = P[:, j] >= thr[j]
        res[t] = dict(accuracy=accuracy_score(Y[:, j], p),
                      precision=precision_score(Y[:, j], p, zero_division=0),
                      recall=recall_score(Y[:, j], p, zero_division=0),
                      f1=f1_score(Y[:, j], p, zero_division=0))
    res["Average"] = {k: float(np.mean([res[t][k] for t in TASKS])) for k in res[TASKS[0]]}
    return res


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda":
        # Native bf16 needs Ampere (sm80+). On a T4 (sm75) is_bf16_supported() is True only via
        # slow emulation, which skips the tensor cores, so use fp16 there.
        native_bf16 = torch.cuda.get_device_capability()[0] >= 8
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    print(f"device={device} amp={amp_dtype}")
    os.makedirs(a.out, exist_ok=True)
    json.dump({"args": vars(a)}, open(os.path.join(a.out, "config.json"), "w"), indent=2)

    # ---------------- data ----------------
    ds = load_dataset("NLBSE/nlbse27-code-comment-classification")
    X = list(ds["train"]["Function"]); Y = np.array(ds["train"]["Label"], dtype=np.int8)
    Xte = list(ds["test"]["Function"]); Yte = np.array(ds["test"]["Label"], dtype=np.int8)
    orig = np.arange(len(X))  # original train-row ids (soft targets are keyed by these)
    if a.sample:
        keep = np.random.default_rng(0).choice(len(X), a.sample, replace=False)
        X = [X[i] for i in keep]; Y = Y[keep]; orig = keep
    if a.test_sample:
        keep = np.random.default_rng(1).choice(len(Xte), a.test_sample, replace=False)
        Xte = [Xte[i] for i in keep]; Yte = Yte[keep]
    i_tr, i_dev = train_test_split(np.arange(len(X)), test_size=a.dev_frac,
                                   stratify=[f"{p}{q}" for p, q in Y], random_state=0)
    Xtr = [X[i] for i in i_tr]; Ytr = Y[i_tr]
    Xdev = [X[i] for i in i_dev]; Ydev = Y[i_dev]
    print(f"train={len(Xtr)} dev={len(Xdev)} test={len(Xte)}")
    Ztr = None
    if a.soft_targets:
        st = np.load(a.soft_targets)
        full = np.full((max(int(st["idx"].max()), int(orig.max())) + 1, 2), np.nan, np.float32)
        full[st["idx"]] = st["z"]
        Ztr = full[orig[i_tr]]
        cover = (~np.isnan(Ztr[:, 0])).mean()
        print(f"soft targets {a.soft_targets}: cover {100 * cover:.1f}% of train rows "
              f"(missing rows use labels only); alpha=({a.alpha_vuln}, {a.alpha_mat}) T={a.kd_T}")
    alpha = torch.tensor([a.alpha_vuln, a.alpha_mat])

    # ---------------- wide features ----------------
    t = time.time()
    lex = LexicalFeatures(a.code_max, a.comment_max, a.char_max)
    Wtr = lex.fit_transform(Xtr); Wdev = lex.transform(Xdev); Wte = lex.transform(Xte)
    joblib.dump(lex, os.path.join(a.out, "lexical.joblib"))
    print(f"wide features: {lex.dim} dims in {time.time() - t:.0f}s")

    # ---------------- model ----------------
    tok = AutoTokenizer.from_pretrained(a.encoder)
    tok.save_pretrained(a.out)
    model = HybridModel(a.encoder, lex.dim, a.layers).to(device)
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    print(f"encoder {a.encoder} layers={model.encoder.config.num_hidden_layers} params={n_enc / 1e6:.1f}M")

    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": a.lr, "weight_decay": 0.01},
        {"params": model.deep_head.parameters(), "lr": a.head_lr, "weight_decay": 0.01},
        {"params": [model.wide_w, model.wide_b], "lr": a.wide_lr, "weight_decay": 0.0},
    ])
    steps_per_epoch = math.ceil(len(Xtr) / a.bs / a.grad_accum)
    total = int(steps_per_epoch * a.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)
    pos_weight = torch.tensor([1.0, a.mat_pos_weight], device=device)

    len_tr = np.array([len(x) for x in Xtr]); len_dev = np.array([len(x) for x in Xdev])
    len_te = np.array([len(x) for x in Xte])
    b_tr = Batcher(Xtr, Wtr, Ytr, tok, a.max_len, device, Ztr)
    alpha = alpha.to(device)
    b_dev = Batcher(Xdev, Wdev, Ydev, tok, a.max_len, device)
    b_te = Batcher(Xte, Wte, Yte, tok, a.max_len, device)

    eval_every = max(1, steps_per_epoch // a.evals_per_epoch)
    rng = np.random.default_rng(a.seed)
    best, step, micro, log = -1.0, 0, 0, []
    t0 = time.time()
    model.train()
    done = False
    epoch = 0
    while not done:
        for ids in length_grouped_batches(len_tr, a.bs, rng):
            ii, am, wx, y = b_tr(ids)
            keep = (torch.rand(len(ids), 1, device=device) >= a.wide_drop).float()
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                fused, deep = model(ii, am, wx, keep)
            zt = b_tr.teacher(ids)
            loss = kd_loss(fused.float(), y, zt, alpha, a.kd_T, pos_weight)
            loss = loss + a.aux * kd_loss(deep.float(), y, zt, alpha, a.kd_T, pos_weight)
            loss = loss + a.wide_wd * model.wide_w.pow(2).sum()
            scaler.scale(loss / a.grad_accum).backward()
            micro += 1
            if micro % a.grad_accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            step += 1
            if step % 50 == 0:
                el = time.time() - t0
                print(f"step {step}/{total} loss {loss.item():.4f} "
                      f"{el / step:.2f}s/step eta {(total - step) * el / step / 60:.0f}min", flush=True)
            if step % eval_every == 0 or (step == total and (not log or log[-1]["step"] != step)):
                Pdev = predict(model, b_dev, len_dev, a.bs * 4, amp_dtype)
                if a.regex_or:
                    Pdev = regex_or(Pdev, Xdev)
                thr = best_thresholds(Ydev, Pdev)
                r = scores(Ydev, Pdev, thr)
                f = r["Average"]["f1"]
                log.append({"step": step, "dev": r, "thr": thr})
                print(f"[dev] step {step}: vuln F1 {r['Vulnerability']['f1']:.4f} "
                      f"MAT F1 {r['MAT']['f1']:.4f} mean {f:.4f} thr {thr}", flush=True)
                if f > best:
                    best = f
                    torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
                    json.dump({"thresholds": thr, "step": step, "dev": r},
                              open(os.path.join(a.out, "best.json"), "w"), indent=2)
            if step >= total:
                done = True
                break
        epoch += 1

    # ---------------- final: best checkpoint, public test once ----------------
    model.load_state_dict(torch.load(os.path.join(a.out, "model.pt"), map_location=device))
    thr = json.load(open(os.path.join(a.out, "best.json")))["thresholds"]
    Pdev = predict(model, b_dev, len_dev, a.bs * 4, amp_dtype)
    Pte = predict(model, b_te, len_te, a.bs * 4, amp_dtype)
    if a.regex_or:
        Pdev, Pte = regex_or(Pdev, Xdev), regex_or(Pte, Xte)
    np.save(os.path.join(a.out, "dev_probs.npy"), Pdev)
    np.save(os.path.join(a.out, "dev_labels.npy"), Ydev)
    res = scores(Yte, Pte, thr)
    np.save(os.path.join(a.out, "test_probs.npy"), Pte)
    json.dump({"args": vars(a), "best_dev_mean_f1": best, "thresholds": thr, "test": res, "log": log},
              open(os.path.join(a.out, "results.json"), "w"), indent=2)
    print("\n=== public test (dev-selected checkpoint and thresholds) ===")
    for k, m in res.items():
        print(f"{k:14s} acc {m['accuracy']:.3f} P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f}")
    print(f"total time {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
