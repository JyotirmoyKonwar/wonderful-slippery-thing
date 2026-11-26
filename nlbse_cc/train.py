"""Training loop (resumable, dev-selected) and batched prediction."""

import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import collate, length_grouped_batches, sorted_batches
from .metrics import best_thresholds, scores, sigmoid
from .utils import save_json


def train_classifier(model, seqs_tr, Ytr, seqs_dev, Ydev, pad_id, device, amp, out, stage, *,
                     seed=0, max_steps=0, resume=True, log_every=200):
    """Multi-label BCE, AdamW with three LR groups (encoder / head / embeddings), linear warmup + decay,
    grad-clip 1.0, length-grouped batches. Evaluates on dev `stage.evals_per_epoch` times per epoch and
    keeps the checkpoint with the best dev mean F1 (dev-tuned thresholds).
    Writes out/model.pt (best), out/best.json, out/last.pt (for resuming; delete after).
    Returns (best dev mean F1, eval log); the model holds the best weights afterwards."""
    from transformers import get_linear_schedule_with_warmup
    os.makedirs(out, exist_ok=True)
    emb = model.encoder.get_input_embeddings().weight
    opt = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p is not emb], "lr": stage.lr, "weight_decay": 0.01},
        {"params": model.head.parameters(), "lr": stage.head_lr, "weight_decay": 0.01},
        {"params": [emb], "lr": stage.emb_lr, "weight_decay": 0.0},
    ])
    len_tr = np.array([len(s) for s in seqs_tr])

    def epoch_batches(ep):  # deterministic per epoch, so a resumed run sees the same order
        return length_grouped_batches(len_tr, stage.batch_size, np.random.default_rng(seed + ep))

    steps_per_epoch = len(epoch_batches(0))
    total = steps_per_epoch * stage.epochs
    if max_steps:
        total = min(total, max_steps)
    sched = get_linear_schedule_with_warmup(opt, int(stage.warmup * total), total)
    scaler = torch.amp.GradScaler(enabled=amp == torch.float16)
    eval_every = max(1, min(steps_per_epoch // stage.evals_per_epoch, total))
    Yt = torch.from_numpy(Ytr.astype(np.float32))

    best, step, log = -1.0, 0, []
    last = os.path.join(out, "last.pt")
    if resume and os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); best, step, log = ck["best"], ck["step"], ck["log"]
        print(f"resumed at step {step}/{total}, best dev mean F1 {best:.4f}")

    def save_last():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "best": best, "step": step, "log": log}, last + ".tmp")
        os.replace(last + ".tmp", last)

    print(f"{steps_per_epoch} steps/epoch, {total} total steps, eval every {eval_every}", flush=True)
    t0, step0 = time.time(), step
    model.train()
    while step < total:
        ep, offset = divmod(step, steps_per_epoch)
        for ids in epoch_batches(ep)[offset:]:
            ii, am = collate(seqs_tr, ids, pad_id, device)
            with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
                logits = model(ii, am)
            loss = F.binary_cross_entropy_with_logits(logits.float(), Yt[ids].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            step += 1
            if step % log_every == 0:
                el = (time.time() - t0) / (step - step0)
                print(f"step {step}/{total} ep {ep + 1} loss {loss.item():.4f} {el:.3f}s/step "
                      f"eta {(total - step) * el / 60:.0f}min", flush=True)
            if step % eval_every == 0 or step == total:
                Pdev = sigmoid(predict_logits(model, seqs_dev, pad_id, device, amp))
                thr = best_thresholds(Ydev, Pdev); r = scores(Ydev, Pdev, thr); f = r["Average"]["f1"]
                log.append({"step": step, "dev": r, "thr": thr, "elapsed_min": (time.time() - t0) / 60})
                print(f"[dev] step {step}: vuln F1 {r['Vulnerability']['f1']:.4f} MAT F1 {r['MAT']['f1']:.4f} "
                      f"mean {f:.4f} thr {thr}", flush=True)
                if f > best:
                    best = f
                    torch.save(model.state_dict(), os.path.join(out, "model.pt"))
                    save_json({"thresholds": thr, "step": step, "dev": r}, os.path.join(out, "best.json"))
                save_last()
            if step >= total:
                break
    print(f"training done ({(time.time() - t0) / 60:.1f} min this session), best dev mean F1 {best:.4f}")
    model.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location=device))
    return best, log


def predict_logits(model, seqs, pad_id, device, amp, bs=64):
    """Logits [N, 2] in input order (length-sorted batches internally)."""
    was = model.training
    model.eval()
    z = np.zeros((len(seqs), 2), dtype=np.float32)
    with torch.no_grad():
        for ids in sorted_batches([len(s) for s in seqs], bs):
            ii, am = collate(seqs, ids, pad_id, device)
            with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
                z[ids] = model(ii, am).float().cpu().numpy()
    model.train(was)
    return z
