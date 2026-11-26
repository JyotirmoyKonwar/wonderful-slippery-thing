"""flib: shared code for the final-sweep notebooks (f1_train_*, f9_bench_compare).

Generated into every notebook by final/make_notebooks.py; edit it here, not in the notebooks.
Only the `Function` text is a model input. No regex/rule post-processing: one neural model
predicts both labels.

Contents
  env       set_seed(), setup(), Tee (stdout -> log file), save_json(), hardware(), guard_path()
  data      load_data(): official train/test (whitespace-normalised) + the 10% stratified dev
            split used by every earlier run (random_state=0)
  tokenizer load_tok() (adds the whitespace normaliser to the tokenizer itself: attach_ws_normalizer,
            check_tokenizer_normalizes), codet5_bpe(), fvt_embeddings()
  model     build_encoder(), truncate_layers(), make_classifier() (state-dict compatible with the
            earlier S3/S4 students), PaddingRobust (sorts, trims padding and buckets INSIDE forward,
            so the cost does not depend on how the caller pads or batches)
  train     kd_loss(), train_classifier() (resumable, dev-selected), predict_logits()
  checks    check_equivalence() (fp32, or fp16/bf16 autocast), analytic_gflops() (hand count incl.
            attention, next to the profiler number)
  metrics   best_thresholds(), scores(), composite(), paired_bootstrap()
  timing    benchmark(): official-style loop (profiler + reps inside the timed region)
  io        export_run(), load_run(): exported model folders (new and legacy kd6 layout)
"""

import json
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

TASKS = ["Vulnerability", "MAT"]
DATASET = "NLBSE/nlbse27-code-comment-classification"
MAX_RUNTIME, MAX_GFLOPS = 1000, 3_000_000
BASE_ID = "Salesforce/codet5-small"


# ============================================================================ env
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def setup(seed=0):
    """Returns (device, amp_dtype): bf16 on Ampere+, fp16 on T4 (sm75), no autocast on CPU."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = None
    if device.type == "cuda":
        amp = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        print(torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
    print("device", device, "| amp", amp, "| torch", torch.__version__)
    return device, amp


class Tee:
    """Copies everything printed to a log file as well (so `tail -f` works while a notebook runs
    headless). Use: sys.stdout = Tee(path)."""

    def __init__(self, path):
        self.f = open(path, "a", buffering=1)
        self.out = sys.stdout.out if isinstance(sys.stdout, Tee) else sys.stdout   # re-run: don't nest

    def write(self, s):
        self.out.write(s); self.f.write(s)

    def flush(self):
        self.out.flush(); self.f.flush()

    def __getattr__(self, k):
        return getattr(self.out, k)


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, torch.Tensor):
            return o.tolist()
        raise TypeError(type(o))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=conv)
    os.replace(tmp, path)


def hardware():
    import platform
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"gpu": gpu, "cpu": platform.processor() or platform.machine(), "n_cpu": os.cpu_count(),
            "torch": torch.__version__}


def guard_path(write_dir, protected):
    """Refuse to write inside a protected (read-only) folder, e.g. the earlier runs."""
    if not protected:
        return
    w, p = os.path.realpath(write_dir), os.path.realpath(protected)
    assert not (w == p or w.startswith(p + os.sep)), f"refusing to write inside the read-only folder {p}"


# ============================================================================ data
_WS = re.compile(r"\s+")


def normalize_ws(code):
    """Must match preprocessing/preprocess.py (the domain tokenizer was trained on this)."""
    return _WS.sub(" ", code).strip()


def load_data(data_dir="", sample=0, test_sample=0, dev_frac=0.1):
    """Returns dict X, Y (full official train, normalised), idx_tr / idx_dev (original row ids;
    dev = 10% stratified on the joint label, random_state=0, identical to every earlier run when
    sample=0), Xte, Yte (public validation split, called `test` on the Hub).
    data_dir: optional load_from_disk() folder made by preprocessing/preprocess.py."""
    if data_dir and os.path.isdir(data_dir):
        from datasets import load_from_disk
        ds = load_from_disk(data_dir); norm = False
        print("data from", data_dir)
    else:
        from datasets import load_dataset
        ds = load_dataset(DATASET); norm = True
    X = list(ds["train"]["Function"]); Y = np.array(list(ds["train"]["Label"]), dtype=np.int8)
    Xte = list(ds["test"]["Function"]); Yte = np.array(list(ds["test"]["Label"]), dtype=np.int8)
    if norm:
        X = [normalize_ws(x) for x in X]; Xte = [normalize_ws(x) for x in Xte]
    pool = np.arange(len(X))
    if sample:
        pool = np.random.default_rng(0).choice(len(X), sample, replace=False)
    if test_sample:
        keep = np.random.default_rng(1).choice(len(Xte), test_sample, replace=False)
        Xte = [Xte[i] for i in keep]; Yte = Yte[keep]
    i_tr, i_dev = train_test_split(np.arange(len(pool)), test_size=dev_frac,
                                   stratify=[f"{p}{q}" for p, q in Y[pool]], random_state=0)
    d = dict(X=X, Y=Y, idx_tr=pool[i_tr], idx_dev=pool[i_dev], Xte=Xte, Yte=Yte)
    print(f"train={len(d['idx_tr'])} dev={len(d['idx_dev'])} validation(test)={len(Xte)} | "
          f"positive rate (train) {Y[d['idx_tr']].mean(0).round(4)}")
    return d


def rows(d, idx):
    return [d["X"][i] for i in idx]


# ============================================================================ tokenizer
def _py_ws_class():
    """Oniguruma character class with exactly the characters Python's re `\\s` matches in str
    patterns (Unicode whitespace plus \\x1c-\\x1f), so the tokenizer's normaliser and normalize_ws()
    agree character for character."""
    chars = [c for c in range(0x110000) if _WS.fullmatch(chr(c))]
    return "[" + "".join(f"\\x{{{c:x}}}" for c in chars) + "]+"


def attach_ws_normalizer(tok):
    """Puts normalize_ws() INSIDE the tokenizer (tokenizer.json), so the exported tokenizer gives
    the same ids on raw clang-formatted text as on pre-normalised text. Without it, a harness that
    feeds the raw `Function` column (the official notebook does) would hand the domain tokenizer
    whitespace it never saw in training. Idempotent; returns tok."""
    from tokenizers import Regex, normalizers
    bt = tok.backend_tokenizer
    probe = " \t a \n\n b\x1c "
    if bt.normalizer is not None and bt.normalizer.normalize_str(probe) == normalize_ws(probe):
        return tok
    ours = [normalizers.Replace(Regex(_py_ws_class()), " "), normalizers.Strip()]
    bt.normalizer = normalizers.Sequence(ours + ([bt.normalizer] if bt.normalizer is not None else []))
    return tok


def check_tokenizer_normalizes(tok, texts, n=2000, seed=0):
    """Number of rows (of a sample) whose ids differ between raw and normalize_ws() text: must be 0."""
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(texts), min(n, len(texts)), replace=False)
    raw = [texts[i] for i in ids]
    a = tok(raw, truncation=False)["input_ids"]
    b = tok([normalize_ws(x) for x in raw], truncation=False)["input_ids"]
    return sum(x != y for x, y in zip(a, b))


def load_tok(path):
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast.from_pretrained(path)
    assert tok.pad_token_id == 0, tok.pad_token_id
    return attach_ws_normalizer(tok)


def train_domain_tokenizer(texts, out_dir, vocab_size=32000, min_freq=2, max_len=512):
    """Byte-level BPE trained on `texts` (the normalised TRAIN portion, never dev/test), CodeT5's
    special-token ids kept (<pad>=0 <s>=1 </s>=2 <unk>=3 <mask>=4). Same recipe as kd6 (kdlib), so
    it rebuilds the S3 tokenizer, plus the whitespace normaliser. Saved atomically to out_dir."""
    import shutil, tempfile
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast
    specials = ["<pad>", "<s>", "</s>", "<unk>", "<mask>"]
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tr = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_freq, special_tokens=specials,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tk.train_from_iterator(texts, tr, length=len(texts))
    assert [tk.token_to_id(s) for s in specials] == [0, 1, 2, 3, 4]
    tk.decoder = decoders.ByteLevel()
    tk.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", tk.token_to_id("<s>")), ("</s>", tk.token_to_id("</s>"))])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="</s>", bos_token="<s>",
                                  unk_token="<unk>", mask_token="<mask>", model_max_length=max_len)
    attach_ws_normalizer(tok)
    parent = os.path.dirname(os.path.abspath(out_dir))
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=parent, prefix=".tok_tmp_")
    tok.save_pretrained(tmp)
    if os.path.exists(os.path.join(out_dir, "tokenizer.json")):   # another run got there first
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        shutil.rmtree(out_dir, ignore_errors=True)
        os.replace(tmp, out_dir)
    return load_tok(out_dir)


def codet5_bpe(model_id=BASE_ID):
    """CodeT5's original byte-level BPE (for Fast Vocabulary Transfer)."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer, models, pre_tokenizers
    tk = Tokenizer(models.BPE.from_file(hf_hub_download(model_id, "vocab.json"),
                                        hf_hub_download(model_id, "merges.txt")))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return tk


def fvt_embeddings(old_emb, old_tk, new_tok):
    """Fast Vocabulary Transfer: copy rows of identical tokens, average old sub-pieces otherwise."""
    old_vocab = old_tk.get_vocab()
    W = torch.empty(len(new_tok), old_emb.shape[1], dtype=old_emb.dtype)
    n = [0, 0, 0]
    for t, i in new_tok.get_vocab().items():
        if t in old_vocab:
            W[i] = old_emb[old_vocab[t]]; n[0] += 1; continue
        pieces = [p.id for p in old_tk.model.tokenize(t)]
        if pieces:
            W[i] = old_emb[pieces].mean(0); n[1] += 1
        else:
            W[i] = old_emb.mean(0); n[2] += 1
    print(f"FVT: {n[0]} copied, {n[1]} averaged from sub-pieces, {n[2]} fallback")
    return W


def pretokenize(tok, texts, max_len, bs=4096):
    out = []
    for s in range(0, len(texts), bs):
        out += tok(texts[s:s + bs], truncation=True, max_length=max_len)["input_ids"]
    return out


# ============================================================================ model
def build_encoder(path_or_id):
    from transformers import T5EncoderModel
    return T5EncoderModel.from_pretrained(path_or_id)


def truncate_layers(enc, n):
    """Keep the first n T5 blocks (block 0 holds the relative-position bias, so it is always kept)."""
    assert 1 <= n <= len(enc.encoder.block), (n, len(enc.encoder.block))
    enc.encoder.block = nn.ModuleList(list(enc.encoder.block)[:n])
    enc.config.num_layers = n


def n_layers(enc):
    return len(enc.encoder.block)


class Classifier(nn.Module):
    """Encoder -> masked mean pooling -> Dropout-Linear(h,h)-GELU-Dropout-Linear(h,2).
    Keys (encoder.*, head.*) match the earlier kd6 students, so their head.pt loads directly."""

    def __init__(self, encoder, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        h = encoder.config.d_model
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(h, h), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(h, 2))

    def forward(self, input_ids, attention_mask):
        hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(hs.dtype)
        return self.head((hs * m).sum(1) / m.sum(1).clamp(min=1))


def make_classifier(encoder, dropout=0.1):
    return Classifier(encoder, dropout)


class PaddingRobust(nn.Module):
    """Inference wrapper: same inputs/outputs as Classifier (input_ids, attention_mask -> logits
    [B, 2]), but the work done does not depend on how the caller padded or batched.

    Inside forward: (1) rows are compacted to right padding if needed, (2) sorted by real length,
    (3) split into chunks of rows whose length falls in the same `bin_width`-token bin (at most
    `chunk_tokens` tokens and `max_rows` rows per chunk), each trimmed to its own longest row,
    (4) rows longer than `max_len` are cut like the tokenizer does (first max_len-1 tokens + the
    final </s>), (5) logits are scattered back to the input order.
    Pad positions are masked in attention and pooling, so trimming them does not change the
    result (check_equivalence() verifies this in fp32).
    Why bins: on the public split, a random 600-row batch padded to 512 costs 1.40x the
    padding-free FLOPs with token-budget chunks alone, 1.10x with 32-token bins (length-sorted
    input: 1.01x either way)."""

    def __init__(self, clf, max_len=512, chunk_tokens=32768, max_rows=1024, bin_width=32):
        super().__init__()
        self.clf, self.max_len, self.chunk_tokens, self.max_rows = clf, max_len, chunk_tokens, max_rows
        self.bin_width = bin_width

    def _cut(self, ii, a, lens):
        M = self.max_len
        out_ii, out_a = ii[:, :M].clone(), a[:, :M].clone()
        long = lens > M
        if bool(long.any()):
            last = ii.gather(1, (lens - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
            out_ii[long, M - 1] = last[long]
        return out_ii, out_a

    def forward(self, input_ids, attention_mask):
        B, T = input_ids.shape
        am = attention_mask
        lengths = am.sum(1)
        pos = torch.arange(T, device=am.device)
        if not bool((am.bool() == (pos.unsqueeze(0) < lengths.unsqueeze(1))).all()):
            perm = torch.argsort((am == 0).to(torch.int8), dim=1, stable=True)   # real tokens first, order kept
            input_ids, am = input_ids.gather(1, perm), am.gather(1, perm)
        L = lengths.clamp(min=1).cpu()
        order = torch.argsort(L, descending=True, stable=True)
        Ls = L[order]
        Lb = Ls.clamp(max=self.max_len).tolist()          # length used for binning (after the cut)
        outs, s = [], 0
        while s < B:
            m = int(Ls[s]); mm = Lb[s]
            n = max(1, min(self.max_rows, self.chunk_tokens // mm, B - s))
            if self.bin_width:
                b, k = (mm - 1) // self.bin_width, 1
                while k < n and (Lb[s + k] - 1) // self.bin_width == b:
                    k += 1
                n = k
            idx_cpu = order[s:s + n]
            idx = idx_cpu.to(input_ids.device)
            ii, a = input_ids.index_select(0, idx)[:, :m], am.index_select(0, idx)[:, :m]
            if m > self.max_len:
                ii, a = self._cut(ii, a, Ls[s:s + n].to(input_ids.device))
            outs.append((idx, self.clf(ii, a)))
            s += n
        out = outs[0][1].new_empty((B, outs[0][1].shape[1]))
        for idx, z in outs:
            out[idx] = z.to(out.dtype)
        return out


class PackedT5(nn.Module):
    """Inference-only re-implementation of Classifier's forward (T5 encoder -> masked mean pooling
    -> head) that does not run padding through the linear layers. Same inputs/outputs as
    PaddingRobust, and like it the result does not depend on how the caller pads or batches.

    * Every linear layer (q/k/v fused into one matmul, o, wi, wo) runs once per call on the packed
      [real tokens, d_model] matrix of the whole batch: no padding FLOPs, and 6 matmuls per layer
      instead of 6 per length bin.
    * Only attention is padded: rows are sorted and split into `bin_width`-token length bins
      (as in PaddingRobust), each bin attends over its own longest row.
    * The relative position bias + key mask are built once per bin and reused by every layer
      (as T5 does), the attention math (no 1/sqrt(d) scaling, fp32 softmax) is HF's eager path.
    Shares the classifier's parameters (q/k/v are concatenated once at construction, so rebuild it
    after changing weights). Works for width-pruned encoders (any num_heads / d_ff).
    check_equivalence() compares it with the plain classifier in fp32."""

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
            assert a.n_heads == self.H and not getattr(ff, "DenseReluDense").__class__.__name__.endswith("Gated"), \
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
        if not bool((am.bool() == (pos.unsqueeze(0) < lengths.unsqueeze(1))).all()):
            perm = torch.argsort((am == 0).to(torch.int8), dim=1, stable=True)
            input_ids, am = input_ids.gather(1, perm), am.gather(1, perm)
        M = self.max_len
        L = lengths.clamp(min=1).cpu()
        order = torch.argsort(L, descending=True, stable=True)
        Ls = L[order]
        Lc = Ls.clamp(max=M)                                   # lengths after the tokenizer-style cut
        # ---- bins of sorted rows (identical rule to PaddingRobust)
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
        offs = torch.cumsum(torch.cat([Lc.new_zeros(1), Lc]), 0).tolist()   # token offset per sorted row
        # per chunk: gather index into packed (+1 zero row at N for padding), valid mask, bias+mask
        plan = []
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


class FastT5(PackedT5):
    """PackedT5 with fewer kernel launches per forward (same math, same logits up to fp rounding):
    * RMSNorm as ONE fused kernel (F.rms_norm, torch >= 2.4) instead of ~7 elementwise ops on the
      fp32 [tokens, d] residual stream, 2x per block + final;
    * the relative-position bias + key mask per bin is cast to the compute dtype ONCE per call and
      reused by every block (PackedT5 re-casts it in every block);
    * bin_width is a parameter (default 64): fewer, slightly more padded attention calls.
    On a T4 the measured runtime (profiler inside the timed region) is dominated by per-op overhead,
    so fewer ops = less runtime; f9 times it next to PackedT5 and keeps the faster one."""

    def __init__(self, clf, max_len=512, chunk_tokens=32768, max_rows=1024, bin_width=64):
        super().__init__(clf, max_len, chunk_tokens, max_rows, bin_width)
        self._fused_rms = hasattr(F, "rms_norm")

    def _rms(self, ln, x):
        if self._fused_rms:
            return F.rms_norm(x.float(), (x.shape[-1],), ln.weight.float(), ln.variance_epsilon)
        return PackedT5._rms(ln, x)

    def forward(self, input_ids, attention_mask):
        dev = input_ids.device
        B, T = input_ids.shape
        am = attention_mask
        lengths = am.sum(1)
        pos = torch.arange(T, device=dev)
        if not bool((am.bool() == (pos.unsqueeze(0) < lengths.unsqueeze(1))).all()):
            perm = torch.argsort((am == 0).to(torch.int8), dim=1, stable=True)
            input_ids, am = input_ids.gather(1, perm), am.gather(1, perm)
        M = self.max_len
        L = lengths.clamp(min=1).cpu()
        order = torch.argsort(L, descending=True, stable=True)
        Ls = L[order]
        Lc = Ls.clamp(max=M)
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
        ids_s = input_ids.index_select(0, order.to(dev))[:, :min(T, M)].clone()
        long = Ls > M
        if bool(long.any()):
            ii_full = input_ids.index_select(0, order.to(dev))
            last = ii_full.gather(1, (Ls.to(dev) - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
            lm = long.to(dev)
            ids_s[lm, M - 1] = last[lm]
        Lc_d = Lc.to(dev)
        valid = torch.arange(ids_s.shape[1], device=dev).unsqueeze(0) < Lc_d.unsqueeze(1)
        x = self.emb(ids_s[valid]).float()
        N = x.shape[0]
        offs = torch.cumsum(torch.cat([Lc.new_zeros(1), Lc]), 0).tolist()
        # compute dtype of the attention inputs (fp16 under T4 autocast): cast each bias once here
        cdt = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else x.dtype
        plan = []
        for s, n, m in chunks:
            v = valid[s:s + n, :m]
            g = torch.full((n, m), N, dtype=torch.long, device=dev)
            g[v] = torch.arange(offs[s], offs[s + n], device=dev)
            neg = torch.finfo(torch.float32).min
            mask = torch.zeros((n, 1, 1, m), device=dev).masked_fill(~v[:, None, None, :], neg)
            bias = (self._pos_bias(m, dev) + mask).to(cdt).expand(n, self.H, m, m)
            plan.append((g.view(-1), v.reshape(-1).nonzero().squeeze(1), offs[s], offs[s + n], n, m, bias))
        H, dk = self.H, self.dk
        for blk in self.blocks:
            h = self._rms(blk["ln1"], x)
            qkv = F.linear(h, blk["wqkv"])
            qkv = torch.cat([qkv, qkv.new_zeros(1, qkv.shape[1])], 0)
            att = qkv.new_empty((N, H * dk))
            for g, v, t0, t1, n, m, bias in plan:
                q, k, vv = qkv.index_select(0, g).view(n, m, 3, H, dk).permute(2, 0, 3, 1, 4)
                o = F.scaled_dot_product_attention(q, k, vv, attn_mask=bias if bias.dtype == q.dtype else bias.to(q.dtype),
                                                   scale=1.0)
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


def make_wrapper(kind, clf, max_len=512):
    return {"packed": PackedT5, "fast": FastT5, "robust": PaddingRobust}[kind](clf, max_len).eval()


# ============================================================================ structured pruning
def taylor_importance(clf, seqs, Y, pad_id, device, n_batches=200, bs=32, seed=0, Z=None, alpha=(1.0, 1.0), T=2.0):
    """First-order Taylor importance of structured groups, from the task loss on random train rows:
    per batch, s_group = (sum over the group's weights of w * dL/dw)^2, summed over batches
    (= the squared first-order estimate of the loss change when the group is zeroed).
      ffn[l, j]  FFN neuron j of block l: row j of wi and column j of wo
      head[h]    head h, summed over all blocks (q/k/v rows and o columns of that head).
                 Heads are pruned with the SAME index set in every block, because T5 computes the
                 relative position bias once (block 0) and every block reuses it per head.
    Runs in fp32 with dropout off. Z (teacher logits) optional, as in kd_loss."""
    was = clf.training
    clf.eval()
    blocks = clf.encoder.encoder.block
    a0 = blocks[0].layer[0].SelfAttention
    H, dk = a0.n_heads, a0.key_value_proj_dim
    ffn = torch.zeros(len(blocks), blocks[0].layer[1].DenseReluDense.wi.weight.shape[0], dtype=torch.float64)
    head = torch.zeros(H, dtype=torch.float64)
    rng = np.random.default_rng(seed)
    Yt = torch.as_tensor(np.asarray(Y, np.float32))
    for _ in range(n_batches):
        ids = rng.choice(len(seqs), bs, replace=False)
        ii, am = collate(seqs, ids, pad_id, device)
        clf.zero_grad(set_to_none=True)
        zt = None if Z is None else torch.as_tensor(np.asarray(Z, np.float32)[ids]).to(device)
        kd_loss(clf(ii, am).float(), Yt[ids].to(device), zt, alpha, T).backward()
        with torch.no_grad():
            for l, b in enumerate(blocks):
                d = b.layer[1].DenseReluDense
                s = (d.wi.weight * d.wi.weight.grad).sum(1) + (d.wo.weight * d.wo.weight.grad).sum(0)
                ffn[l] += s.double().cpu() ** 2
                a = b.layer[0].SelfAttention
                s = sum((lin.weight * lin.weight.grad).view(H, dk, -1).sum((1, 2)) for lin in (a.q, a.k, a.v))
                s = s + (a.o.weight * a.o.weight.grad).view(-1, H, dk).sum((0, 2))
                head += s.double().cpu() ** 2
    clf.zero_grad(set_to_none=True)
    clf.train(was)
    return {"ffn": ffn, "head": head}


def _sub_linear(lin, rows=None, cols=None):
    W = lin.weight.data
    if rows is not None:
        W = W[rows]
    if cols is not None:
        W = W[:, cols]
    new = nn.Linear(W.shape[1], W.shape[0], bias=lin.bias is not None).to(W.device, W.dtype)
    new.weight.data.copy_(W)
    if lin.bias is not None:
        new.bias.data.copy_(lin.bias.data if rows is None else lin.bias.data[rows])
    return new


def prune_encoder(enc, imp, d_ff=None, n_heads=None):
    """Structured width pruning of a T5 encoder, in place: keep the `d_ff` most important FFN
    neurons of every block and the `n_heads` most important heads (same set in every block; the
    relative position bias keeps those heads' columns). Uniform widths, so config.d_ff /
    config.num_heads describe the result and save_pretrained / from_pretrained just work.
    Returns the kept indices."""
    blocks = enc.encoder.block
    a0 = blocks[0].layer[0].SelfAttention
    H, dk = a0.n_heads, a0.key_value_proj_dim
    kept = {}
    if d_ff and d_ff < blocks[0].layer[1].DenseReluDense.wi.weight.shape[0]:
        kept["ffn"] = []
        for l, b in enumerate(blocks):
            d = b.layer[1].DenseReluDense
            keep = torch.sort(torch.topk(imp["ffn"][l], d_ff).indices).values.to(d.wi.weight.device)
            d.wi, d.wo = _sub_linear(d.wi, rows=keep), _sub_linear(d.wo, cols=keep)
            kept["ffn"].append(keep.tolist())
        enc.config.d_ff = d_ff
    if n_heads and n_heads < H:
        keep_h = torch.sort(torch.topk(imp["head"], n_heads).indices).values
        dev = a0.q.weight.device
        cols = torch.cat([torch.arange(h * dk, (h + 1) * dk) for h in keep_h.tolist()]).to(dev)
        for b in blocks:
            a = b.layer[0].SelfAttention
            a.q, a.k, a.v = (_sub_linear(x, rows=cols) for x in (a.q, a.k, a.v))
            a.o = _sub_linear(a.o, cols=cols)
            a.n_heads, a.inner_dim = n_heads, n_heads * dk
            if a.has_relative_attention_bias:
                old = a.relative_attention_bias
                new = nn.Embedding(old.num_embeddings, n_heads).to(dev, old.weight.dtype)
                new.weight.data.copy_(old.weight.data[:, keep_h.to(dev)])
                a.relative_attention_bias = new
        enc.config.num_heads = n_heads
        kept["heads"] = keep_h.tolist()
    return kept


def check_equivalence(clf, robust, seqs, pad_id, device, n=64, max_len=512, seed=0, dtype=None):
    """Max |logit difference| between the plain classifier on max_len-padded input and a wrapper
    (PaddingRobust / PackedT5) on the same input. dtype=None: fp32, no autocast (exactness check).
    dtype=torch.float16 / bfloat16: both run under that autocast, as at submission time (a T4 runs
    fp16), so this catches half-precision problems (e.g. the -inf key mask) that fp32 hides.
    Returns nan for a half dtype on CPU.
    n stays small: the plain model's fp32 attention on n x 512 tokens needs ~n x 8 MB per copy."""
    if dtype is not None and device.type != "cuda":
        return float("nan")
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(seqs), min(n, len(seqs)), replace=False)
    ii, am = collate(seqs, ids, pad_id, device, pad_to=max_len)
    was = clf.training
    clf.eval()
    import contextlib
    ac = contextlib.nullcontext() if dtype is None else torch.autocast(device_type=device.type, dtype=dtype)
    with torch.no_grad(), ac:
        a = clf(ii, am).float()
        b = robust(ii, am).float()
    clf.train(was)
    return float((a - b).abs().max())


HALF_TOL = 0.05   # max |dlogit| accepted between plain and wrapped model under fp16/bf16 autocast


# ============================================================================ analytic FLOPs
def analytic_gflops(clf, seqs, max_len=512):
    """FLOPs of one pass over `seqs` counted by hand, on real tokens only (lengths after the
    tokenizer-style cut): every linear layer (q/k/v/o, FFN, head) AND attention (QK^T and AV),
    multiply-add = 2 FLOPs. The official torch-profiler number misses some of this: sparse matmuls
    and (depending on the kernel) scaled_dot_product_attention count 0. Report both in the paper;
    the score uses the profiler number because that is what the organisers measure."""
    cfg = clf.encoder.config
    d, inner, d_ff, n_l = cfg.d_model, cfg.num_heads * cfg.d_kv, cfg.d_ff, len(clf.encoder.encoder.block)
    L = np.minimum(np.array([len(s) for s in seqs], np.float64), max_len)
    tok = L.sum()
    linear = n_l * tok * 2 * (4 * d * inner + 2 * d * d_ff)
    attention = n_l * 2 * 2 * inner * (L ** 2).sum()
    head = len(L) * 2 * (d * d + d * 2)
    return dict(total=(linear + attention + head) / 1e9, linear=linear / 1e9, attention=attention / 1e9)


# ============================================================================ batching
def collate(seqs, ids, pad_id, device, pad_to=None):
    m = pad_to or max(len(seqs[i]) for i in ids)
    ii = torch.full((len(ids), m), pad_id, dtype=torch.long)
    am = torch.zeros((len(ids), m), dtype=torch.long)
    for r, i in enumerate(ids):
        s = seqs[i][:m]; ii[r, :len(s)] = torch.tensor(s); am[r, :len(s)] = 1
    return ii.to(device, non_blocking=True), am.to(device, non_blocking=True)


def sorted_batches(lengths, bs):
    order = np.argsort(-np.asarray(lengths), kind="stable")
    return [order[i:i + bs] for i in range(0, len(order), bs)]


def length_grouped_batches(lengths, bs, rng, mega=50):
    idx = rng.permutation(len(lengths)); batches = []
    for s in range(0, len(idx), bs * mega):
        chunk = idx[s:s + bs * mega]
        chunk = chunk[np.argsort(-lengths[chunk], kind="stable")]
        batches += [chunk[i:i + bs] for i in range(0, len(chunk), bs)]
    rng.shuffle(batches)
    return batches


# ============================================================================ loss / training
def kd_loss(z_s, y, z_t=None, alpha=(1.0, 1.0), T=2.0):
    """Per-task Bernoulli loss. Without teacher logits this is plain BCE (labels only).
    With z_t: a * BCE(z_s, y) + (1 - a) * T^2 * BCE(sigmoid(z_s/T), sigmoid(z_t/T)); rows with a
    NaN teacher logit get the hard loss only."""
    hard = F.binary_cross_entropy_with_logits(z_s, y, reduction="none")
    if z_t is None:
        return hard.mean()
    a = torch.tensor(alpha, dtype=z_s.dtype, device=z_s.device).expand_as(hard)
    ok = ~torch.isnan(z_t)
    zt = torch.where(ok, z_t, torch.zeros_like(z_t))
    soft = F.binary_cross_entropy_with_logits(z_s / T, torch.sigmoid(zt / T), reduction="none") * T * T
    a = torch.where(ok, a, torch.ones_like(a))
    return (a * hard + (1 - a) * soft).mean()


def train_classifier(model, seqs_tr, Ytr, seqs_dev, Ydev, pad_id, device, amp, out, *,
                     epochs=5, bs=32, lr=1e-4, head_lr=1e-3, emb_lr=None, warmup=0.06,
                     evals_per_epoch=4, seed=0, Ztr=None, alpha=(1.0, 1.0), T=2.0,
                     max_steps=0, resume=True, log_every=200, select="best", fixed_thr=None):
    """Same loop as the kd6 students. select="best": keeps the checkpoint with the best dev mean F1
    (dev-tuned thresholds). select="last" (full-data training, dev rows are IN the training set so
    dev cannot pick anything): keeps the final weights and records `fixed_thr` (the thresholds of
    the held-out twin run); dev scores are still logged but are in-sample.
    Writes out/model.pt, out/best.json, out/last.pt (for resuming)."""
    from transformers import get_linear_schedule_with_warmup
    emb_params = [model.encoder.get_input_embeddings().weight] if emb_lr else []
    emb_ids = {id(p) for p in emb_params}
    groups = [{"params": [p for p in model.encoder.parameters() if id(p) not in emb_ids], "lr": lr,
               "weight_decay": 0.01},
              {"params": model.head.parameters(), "lr": head_lr, "weight_decay": 0.01}]
    if emb_params:
        groups.append({"params": emb_params, "lr": emb_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    len_tr = np.array([len(s) for s in seqs_tr])

    def epoch_batches(ep):  # deterministic per epoch, so a resumed run sees the same order
        return length_grouped_batches(len_tr, bs, np.random.default_rng(seed + ep))

    steps_per_epoch = len(epoch_batches(0))
    total = int(steps_per_epoch * epochs)
    if max_steps:
        total = min(total, max_steps)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
    scaler = torch.amp.GradScaler(enabled=amp == torch.float16)
    eval_every = max(1, min(steps_per_epoch // evals_per_epoch, total))
    Yt = torch.from_numpy(Ytr.astype(np.float32))
    Zt = None if Ztr is None else torch.from_numpy(np.asarray(Ztr, dtype=np.float32))

    best, step, log = -1.0, 0, []
    if resume and os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); best, step, log = ck["best"], ck["step"], ck["log"]
        print(f"resumed at step {step}/{total}, best dev mean F1 {best:.4f}")

    def save_last():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "best": best, "step": step, "log": log}, f"{out}/last.pt.tmp")
        os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")

    print(f"{steps_per_epoch} steps/epoch, {total} total steps, eval every {eval_every}, "
          f"KD={'on' if Zt is not None else 'off'}", flush=True)
    t0, step0 = time.time(), step
    model.train()
    while step < total:
        ep, offset = divmod(step, steps_per_epoch)
        for ids in epoch_batches(ep)[offset:]:
            ii, am = collate(seqs_tr, ids, pad_id, device)
            with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
                logits = model(ii, am)
            zt = None if Zt is None else Zt[ids].to(device)
            loss = kd_loss(logits.float(), Yt[ids].to(device), zt, alpha, T)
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
                if f > best and select == "best":
                    best = f
                    torch.save(model.state_dict(), f"{out}/model.pt")
                    save_json({"thresholds": thr, "step": step, "dev": r}, f"{out}/best.json")
                save_last()
            if step >= total:
                break
    if select == "last":
        torch.save(model.state_dict(), f"{out}/model.pt.tmp"); os.replace(f"{out}/model.pt.tmp", f"{out}/model.pt")
        save_json({"thresholds": list(fixed_thr), "step": step, "dev": None, "select": "last",
                   "note": "full-data training: thresholds from the held-out twin run"}, f"{out}/best.json")
    print(f"training done ({(time.time() - t0) / 60:.1f} min this session), "
          + (f"best dev mean F1 {best:.4f}" if select == "best" else "kept the final weights (full data)"))
    model.load_state_dict(torch.load(f"{out}/model.pt", map_location=device))
    return best, log


def predict_logits(model, seqs, pad_id, device, amp, bs=64):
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


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, np.float64)))


# ============================================================================ metrics
def best_thresholds(Y, P, grid=None):
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2) if grid is None else grid
    return [float(grid[int(np.argmax([f1_score(Y[:, j], P[:, j] >= t, zero_division=0) for t in grid]))])
            for j in range(Y.shape[1])]


def scores(Y, P, thr):
    res = {}
    for j, t in enumerate(TASKS):
        p = P[:, j] >= thr[j]
        res[t] = dict(accuracy=accuracy_score(Y[:, j], p), precision=precision_score(Y[:, j], p, zero_division=0),
                      recall=recall_score(Y[:, j], p, zero_division=0), f1=f1_score(Y[:, j], p, zero_division=0))
    res["Average"] = {k: float(np.mean([res[t][k] for t in TASKS])) for k in res[TASKS[0]]}
    return res


def score_table(res):
    import pandas as pd
    return pd.DataFrame(res).T[["accuracy", "precision", "recall", "f1"]].round(4)


def composite(f1, runtime_s, gflops):
    return (0.6 * f1 + 0.2 * max((MAX_RUNTIME - runtime_s) / MAX_RUNTIME, 0)
            + 0.2 * max((MAX_GFLOPS - gflops) / MAX_GFLOPS, 0))


def paired_bootstrap(Y, Pa, thra, Pb, thrb, n=2000, seed=0):
    """Mean-F1 difference (a - b) on the same rows, resampled with replacement; thresholds fixed."""
    rng = np.random.default_rng(seed)
    A = np.stack([Pa[:, j] >= thra[j] for j in range(2)], 1)
    B = np.stack([Pb[:, j] >= thrb[j] for j in range(2)], 1)

    def mf1(Yi, Ci):
        return np.mean([f1_score(Yi[:, j], Ci[:, j], zero_division=0) for j in range(2)])
    base = mf1(Y, A) - mf1(Y, B)
    diffs = np.empty(n)
    for b in range(n):
        i = rng.integers(0, len(Y), len(Y))
        diffs[b] = mf1(Y[i], A[i]) - mf1(Y[i], B[i])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(diff=float(base), ci95=(float(lo), float(hi)), p_not_better=float((diffs <= 0).mean()))


# ============================================================================ timing
BENCH_MODES = {
    # name: (sort by length?, batch size, pad every input to max_len?)
    "sorted600": (True, 600, False),     # our submission inference: length-sorted, per-batch padding
    "dynamic64": (True, 64, False),      # how every earlier result in RESULTS.md was timed
    "max600": (False, 600, True),        # caller pads everything to max_len in input order
    "max64": (False, 64, True),          # same, batches of 64: for the plain (unwrapped) model, whose
                                         # attention on a 600x512 batch can run out of memory
}


def benchmark(model, seqs, pad_id, device, amp, mode="sorted600", reps=10, max_len=512):
    """Official-style measurement: per batch, the profiler and `reps` forward passes sit inside
    the timed region; runtime and GFLOPs are summed over batches and averaged over reps.
    `model` can be the plain Classifier or PaddingRobust. Returns (probs in input order,
    runtime_s, gflops)."""
    sort, bs, pad_max = BENCH_MODES[mode]
    order = np.argsort(-np.array([len(s) for s in seqs]), kind="stable") if sort else np.arange(len(seqs))
    model.eval()
    probs = np.zeros((len(seqs), 2), np.float32)
    tt, tf = 0.0, 0.0
    for s in range(0, len(order), bs):
        ids = order[s:s + bs]
        ii, am = collate(seqs, ids, pad_id, device, pad_to=max_len if pad_max else None)
        if device.type == "cuda":
            torch.cuda.synchronize()
        begin = time.time()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
            with torch.profiler.profile(with_flops=True) as p:
                for _ in range(reps):
                    z = model(ii, am)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tt += time.time() - begin
        tf += sum(k.flops for k in p.key_averages()) / 1e9
        probs[ids] = torch.sigmoid(z.float()).cpu().numpy()
    return probs, tt / reps, tf / reps


# ============================================================================ io
def export_run(out, clf, tok, cfg):
    """out/export/{encoder/, head.pt, tokenizer/, model_config.json}: everything inference needs."""
    ex = os.path.join(out, "export")
    os.makedirs(ex, exist_ok=True)
    clf.encoder.save_pretrained(f"{ex}/encoder"); tok.save_pretrained(f"{ex}/tokenizer")
    torch.save(clf.head.state_dict(), f"{ex}/head.pt")
    save_json(cfg, f"{ex}/model_config.json")
    print("exported ->", ex)
    return ex


def load_run(path, device):
    """Loads an exported run (path/export/ or path itself), a legacy kd6 student folder
    (encoder/, head.pt, tokenizer/, student_result.json) or the export of
    codet5-small-domain-tokenizer-train_kaggle.ipynb (encoder/, head.pt, tokenizer/, meta.json).
    Returns (classifier, tokenizer, cfg)."""
    ex = os.path.join(path, "export") if os.path.isdir(os.path.join(path, "export")) else path
    if os.path.exists(f"{ex}/model_config.json"):
        cfg = json.load(open(f"{ex}/model_config.json"))
    elif os.path.exists(f"{ex}/meta.json"):
        m = json.load(open(f"{ex}/meta.json"))
        enc_cfg = json.load(open(f"{ex}/encoder/config.json"))
        cfg = {"name": os.path.basename(os.path.normpath(path)), "layers": enc_cfg["num_layers"],
               "max_len": m["max_len"], "thresholds": m.get("thresholds"), "legacy": True, "kd": False,
               "seed": 0}
    else:
        r = json.load(open(f"{ex}/student_result.json"))
        cfg = {"name": os.path.basename(os.path.normpath(path)), "layers": r["config"]["layers"],
               "max_len": r["config"]["max_len"], "legacy": True,
               "kd": r["variant"] == "kd", "seed": r["seed"]}
    clf = make_classifier(build_encoder(f"{ex}/encoder"))
    clf.head.load_state_dict(torch.load(f"{ex}/head.pt", map_location="cpu"))
    tok = load_tok(f"{ex}/tokenizer")
    return clf.to(device).eval(), tok, cfg
