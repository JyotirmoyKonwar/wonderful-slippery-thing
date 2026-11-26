"""Inference: PackedT5 (padding-free, padding-independent forward), the submission wrapper with the
dev thresholds folded into the logits, prediction on raw text, the official evaluation loop and checks."""

import contextlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import collate
from .metrics import competition_score
from .model import load_model


class PackedT5(nn.Module):
    """Inference-only re-implementation of Classifier.forward (T5 encoder -> masked mean pool -> head) that
    never runs padding through a linear layer, so its cost does not depend on how the caller pads/batches.

    * Rows are compacted to right padding, sorted by length and cut like the tokenizer (> max_len:
      first max_len-1 tokens + the final </s>).
    * Every linear layer (q/k/v fused, o, wi, wo) runs ONCE per call on the packed [real tokens, d] matrix.
    * Only attention is padded: sorted rows are split into `bin_width`-token length bins, each attends over
      its own longest row with SDPA (T5 math: no 1/sqrt(d) scaling, relative position bias + key mask).
    * Logits are scattered back to the input order.
    Same logits as the plain Classifier (max |dlogit| ~5e-6 in fp32). Works for width-pruned encoders.
    Shares the classifier's parameters (q/k/v concatenated once here: rebuild it after changing weights)."""

    def __init__(self, clf, max_len=512, chunk_tokens=32768, max_rows=1024, bin_width=32):
        super().__init__()
        enc = clf.encoder
        self.clf, self.max_len, self.chunk_tokens, self.max_rows = clf, max_len, chunk_tokens, max_rows
        self.bin_width = bin_width
        self.emb = enc.get_input_embeddings()
        self.att0 = enc.encoder.block[0].layer[0].SelfAttention     # owns the relative position bias
        self.H, self.dk = self.att0.n_heads, self.att0.key_value_proj_dim
        self.blocks = []
        for b in enc.encoder.block:
            sa, ff = b.layer[0], b.layer[1]
            a = sa.SelfAttention
            assert a.n_heads == self.H and not ff.DenseReluDense.__class__.__name__.endswith("Gated"), \
                "PackedT5 expects uniform heads and a non-gated FFN"
            wqkv = torch.cat([a.q.weight, a.k.weight, a.v.weight], 0).detach()
            self.blocks.append(dict(ln1=sa.layer_norm, wqkv=wqkv, wo=a.o.weight, ln2=ff.layer_norm,
                                    wi=ff.DenseReluDense.wi.weight, wo2=ff.DenseReluDense.wo.weight))
        self.ln_f = enc.encoder.final_layer_norm
        self._bias = {}

    @staticmethod
    def _rms(ln, x):
        var = x.float().pow(2).mean(-1, keepdim=True)
        return ln.weight * (x * torch.rsqrt(var + ln.variance_epsilon))

    def _pos_bias(self, m, device):
        k = (m, device)
        if k not in self._bias:
            with torch.autocast(device_type=device.type, enabled=False):
                self._bias[k] = self.att0.compute_bias(m, m, device=device).float()   # [1, H, m, m]
        return self._bias[k]

    def forward(self, input_ids, attention_mask):
        dev = input_ids.device
        B, T = input_ids.shape
        am = attention_mask
        lengths = am.sum(1)
        pos = torch.arange(T, device=dev)
        if not bool((am.bool() == (pos.unsqueeze(0) < lengths.unsqueeze(1))).all()):   # left/odd padding
            perm = torch.argsort((am == 0).to(torch.int8), dim=1, stable=True)
            input_ids, am = input_ids.gather(1, perm), am.gather(1, perm)
        M = self.max_len
        L = lengths.clamp(min=1).cpu()
        order = torch.argsort(L, descending=True, stable=True)
        Ls = L[order]
        Lc = Ls.clamp(max=M)                                   # lengths after the tokenizer-style cut
        # ---- length bins of sorted rows
        Lb = Lc.tolist()
        chunks, s = [], 0
        while s < B:
            mm = Lb[s]
            n = max(1, min(self.max_rows, self.chunk_tokens // mm, B - s))
            if self.bin_width:
                b, k = (mm - 1) // self.bin_width, 1
                while k < n and (Lb[s + k] - 1) // self.bin_width == b:
                    k += 1
                n = k
            chunks.append((s, n, mm))
            s += n
        # ---- packed token ids (sorted rows, real tokens only, cut like the tokenizer)
        ids_s = input_ids.index_select(0, order.to(dev))[:, :min(T, M)].clone()
        long = Ls > M
        if bool(long.any()):
            ii_full = input_ids.index_select(0, order.to(dev))
            last = ii_full.gather(1, (Ls.to(dev) - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
            lm = long.to(dev)
            ids_s[lm, M - 1] = last[lm]
        Lc_d = Lc.to(dev)
        valid = torch.arange(ids_s.shape[1], device=dev).unsqueeze(0) < Lc_d.unsqueeze(1)   # [B, Tm]
        x = self.emb(ids_s[valid]).float()                     # [N, d], fp32 residual stream (as HF)
        N = x.shape[0]
        offs = torch.cumsum(torch.cat([Lc.new_zeros(1), Lc]), 0).tolist()
        plan = []   # per bin: gather index into packed (+1 zero row at N), valid positions, bias + key mask
        for s, n, m in chunks:
            v = valid[s:s + n, :m]
            g = torch.full((n, m), N, dtype=torch.long, device=dev)
            g[v] = torch.arange(offs[s], offs[s + n], device=dev)
            neg = torch.finfo(torch.float32).min
            mask = torch.zeros((n, 1, 1, m), device=dev).masked_fill(~v[:, None, None, :], neg)
            plan.append((g.view(-1), v.reshape(-1).nonzero().squeeze(1), offs[s], offs[s + n], n, m,
                         (self._pos_bias(m, dev) + mask).expand(n, self.H, m, m)))
        H, dk = self.H, self.dk
        for blk in self.blocks:
            h = self._rms(blk["ln1"], x)
            qkv = F.linear(h, blk["wqkv"])                     # [N, 3*H*dk]
            qkv = torch.cat([qkv, qkv.new_zeros(1, qkv.shape[1])], 0)
            att = qkv.new_empty((N, H * dk))
            for g, v, t0, t1, n, m, bias in plan:
                q, k, vv = qkv.index_select(0, g).view(n, m, 3, H, dk).permute(2, 0, 3, 1, 4)
                o = F.scaled_dot_product_attention(q, k, vv, attn_mask=bias.to(q.dtype), scale=1.0)
                att[t0:t1] = o.transpose(1, 2).reshape(n * m, H * dk).index_select(0, v)
            x = x + F.linear(att, blk["wo"])
            h = self._rms(blk["ln2"], x)
            x = x + F.linear(F.relu(F.linear(h, blk["wi"])), blk["wo2"])
        x = self._rms(self.ln_f, x)
        row = torch.repeat_interleave(torch.arange(B, device=dev), Lc_d)
        pooled = x.new_zeros((B, x.shape[1])).index_add_(0, row, x.float()) / Lc_d.unsqueeze(1).to(x.dtype)
        z = self.clf.head(pooled)
        out = torch.empty_like(z)
        out[order.to(dev)] = z
        return out


class SubmissionModel(nn.Module):
    """token ids -> SequenceClassifierOutput(logits [B, 2]) for [vulnerability, SATD], like a Hugging Face
    classifier. The dev-tuned thresholds t are folded into the logits (z - log(t / (1 - t))), so the
    official `sigmoid(logits) > 0.5` applies them exactly. `.tokenizer` normalises whitespace itself."""

    def __init__(self, export_dir, device="cpu", inference="packed"):
        super().__init__()
        clf, self.tokenizer, self.cfg = load_model(export_dir, device)
        self.net = clf if inference == "plain" else PackedT5(clf, self.cfg["max_len"]).eval()
        t = torch.tensor(self.cfg["thresholds"], dtype=torch.float32)
        self.register_buffer("shift", torch.log(t / (1 - t)))
        self.to(device).eval()

    def forward(self, input_ids, attention_mask):
        from transformers.modeling_outputs import SequenceClassifierOutput
        z = self.net(input_ids, attention_mask)
        return SequenceClassifierOutput(logits=z - self.shift.to(device=z.device, dtype=z.dtype))

    @torch.no_grad()
    def predict(self, texts, batch_size=600, return_probs=False):
        """Raw `Function` strings -> int array [N, 2] (vulnerability, SATD); probabilities on the 0.5 scale
        (threshold folded in) with return_probs=True."""
        dev = self.shift.device
        out = np.zeros((len(texts), 2), np.float32)
        amp = dev.type == "cuda"
        for s in range(0, len(texts), batch_size):
            enc = self.tokenizer(list(texts[s:s + batch_size]), return_tensors="pt", padding=True, truncation=True,
                                 max_length=self.cfg["max_len"])
            with torch.autocast(device_type=dev.type, enabled=amp):
                z = self(enc["input_ids"].to(dev), enc["attention_mask"].to(dev)).logits
            out[s:s + batch_size] = torch.sigmoid(z.float()).cpu().numpy()
        return out if return_probs else (out > 0.5).astype(np.int8)


def official_evaluation(model, tokenizer, test_df, device, repetitions=10, batch_size=600, verbose=True):
    """The organisers' loop from CodeBERT_baseline.ipynb, unchanged apart from model/tokenizer: the whole
    split tokenised with padding=True (to the longest row, max 512), batches of 600 in input order,
    profiler + `repetitions` forward passes inside the timed region, fp16 autocast on CUDA, sigmoid > 0.5.
    Returns dict(per_task, mean_f1, runtime_s, gflops, score, predictions)."""
    from torch.utils.data import DataLoader, TensorDataset
    model.eval()
    enc = tokenizer(test_df["Function"].tolist(), return_tensors="pt", padding=True, truncation=True, max_length=512)
    loader = DataLoader(TensorDataset(enc["input_ids"], enc["attention_mask"]), batch_size=batch_size)
    total_flops = total_time = 0.0
    predictions = []
    for input_ids, attention_mask in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        begin = time.time()
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                with torch.profiler.profile(with_flops=True) as p:
                    for _ in range(repetitions):
                        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        total_time += time.time() - begin
        total_flops += sum(k.flops for k in p.key_averages()) / 1e9
        predictions.extend((torch.sigmoid(outputs.logits) > 0.5).int().cpu().numpy().tolist())
        del input_ids, attention_mask, outputs
        if device.type == "cuda":
            torch.cuda.empty_cache()
    labels = np.array(test_df["Label"].tolist())
    predictions = np.array(predictions)
    per_task = []
    for j, name in enumerate(["Vulnerability", "MAT"]):
        tp = np.sum((predictions[:, j] == 1) & (labels[:, j] == 1))
        fp = np.sum((predictions[:, j] == 1) & (labels[:, j] == 0))
        fn = np.sum((predictions[:, j] == 0) & (labels[:, j] == 1))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per_task.append({"cat": name, "precision": float(prec), "recall": float(rec),
                         "f1": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0})
    mean_f1 = float(np.mean([r["f1"] for r in per_task]))
    rt, gf = total_time / repetitions, total_flops / repetitions
    res = dict(per_task=per_task, mean_f1=mean_f1, runtime_s=rt, gflops=gf,
               score=competition_score(mean_f1, rt, gf), predictions=predictions)
    if verbose:
        print("----------------RESULTS--------------------")
        print("Compute in GFLOPs:", gf)
        print("Avg runtime in seconds:", rt)
        for r in per_task:
            print(f"  {r['cat']:<14} P {r['precision']:.4f}  R {r['recall']:.4f}  F1 {r['f1']:.4f}")
        print("mean F1:", round(mean_f1, 4), "| submission score:", round(res["score"], 4))
    return res


# ----------------------------------------------------------------------------- checks
def check_equivalence(clf, wrapper, seqs, pad_id, device, n=64, max_len=512, seed=0, dtype=None):
    """Max |logit difference| between the plain classifier on max_len-padded input and `wrapper` on the same
    input. dtype=None: fp32 exactness check; torch.float16/bfloat16: both under that autocast (as on a T4).
    Returns nan for a half dtype on CPU."""
    if dtype is not None and device.type != "cuda":
        return float("nan")
    ids = np.random.default_rng(seed).choice(len(seqs), min(n, len(seqs)), replace=False)
    ii, am = collate(seqs, ids, pad_id, device, pad_to=max_len)
    was = clf.training
    clf.eval()
    ac = contextlib.nullcontext() if dtype is None else torch.autocast(device_type=device.type, dtype=dtype)
    with torch.no_grad(), ac:
        a = clf(ii, am).float()
        b = wrapper(ii, am).float()
    clf.train(was)
    return float((a - b).abs().max())


def analytic_gflops(clf, seqs, max_len=512):
    """FLOPs of one pass over `seqs` counted by hand on real tokens: linear layers + attention (QK^T, AV) +
    head, multiply-add = 2 FLOPs. Reported next to the profiler number the organisers use."""
    cfg = clf.encoder.config
    d, inner, d_ff, n_l = cfg.d_model, cfg.num_heads * cfg.d_kv, cfg.d_ff, len(clf.encoder.encoder.block)
    L = np.minimum(np.array([len(s) for s in seqs], np.float64), max_len)
    linear = n_l * L.sum() * 2 * (4 * d * inner + 2 * d * d_ff)
    attention = n_l * 2 * 2 * inner * (L ** 2).sum()
    head = len(L) * 2 * (d * d + d * 2)
    return dict(total=(linear + attention + head) / 1e9, linear=linear / 1e9, attention=attention / 1e9)
