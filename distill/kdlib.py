"""kdlib: shared code for the teacher-ensemble distillation notebooks (kd0-kd7). See DISTILLATION_PLAN.md.

Only the `Function` text is ever a model input. `Projectname` is not used.

Contents
  env       setup(), output_dir(), find_files(): same output layout on Kaggle / Colab / local.
  data      load_data(): official train/test and the 10% stratified dev split used by every
            earlier notebook (random_state=0). All row ids are ORIGINAL train-row indices, so
            teacher outputs, folds and soft targets line up across notebooks.
            make_folds(): 2-fold cross-fitting split of the train portion, stratified on the
            joint label, exact duplicates (after whitespace normalisation) kept in one fold.
  text      comments(), mat_tag(), normalize_ws(), mat_dense(): MAT-tag/comment features only
            (no CWE features here; those live in distill/lexical.py and are flagged in the plan).
  model     load_tok(), build_encoder() (with layer truncation), Classifier (mean pooling + MLP,
            state-dict compatible with the earlier CodeT5-small / UniXcoder notebooks),
            domain tokenizer + Fast Vocabulary Transfer for CodeT5.
  train     kd_loss(): Bernoulli KD (per-task alpha, temperature T). train_classifier(): resumable
            loop with dev-based checkpoint selection. predict_logits().
  teachers  save_teacher()/load_teacher_files(), fit_temperature(), stacking helpers.
  metrics   best_thresholds(), scores(), regex_or(), composite(), paired_bootstrap().
  timing    benchmark_classifier(): official-style timing (profiler + reps inside the timed
            region), dynamic or max-length padding.
"""

import glob
import hashlib
import json
import math
import os
import random
import re
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

TASKS = ["Vulnerability", "MAT"]
DATASET = "NLBSE/nlbse27-code-comment-classification"
MAX_RUNTIME, MAX_GFLOPS = 1000, 3_000_000
REFERENCE = {"CodeT5-small (public test, dynamic padding)": 0.9248, "CodeBERT baseline": 0.7299}
SEARCH_ROOTS = ["runs", "../runs", "/kaggle/working/runs", "/kaggle/input",
                "/content/drive/MyDrive/nlbse27_runs", "/content/runs"]
# kd_all / kd_bench_t4 set KD_RUNS_ROOT: every output goes there and only there is searched,
# so smoke runs and real runs never see each other's files.
RUNS_ROOT = os.environ.get("KD_RUNS_ROOT") or None
if RUNS_ROOT:
    SEARCH_ROOTS = [RUNS_ROOT]


# ============================================================================ env
def set_seed(s):
    import torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def setup(seed=0):
    """Returns (device, amp_dtype). fp16 on T4 (sm75), bf16 on Ampere+, no autocast on CPU."""
    import torch
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = None
    if device.type == "cuda":
        amp = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        print(torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
    print("device", device, "amp", amp)
    return device, amp


def output_dir(run_name):
    """KD_RUNS_ROOT if set; Kaggle: /kaggle/working/runs; Colab: Drive if mounted/mountable, else
    /content/runs; local: runs/."""
    if RUNS_ROOT:
        base = RUNS_ROOT
    elif os.path.isdir("/kaggle/working"):
        base = "/kaggle/working/runs"
    elif os.path.isdir("/content/drive/MyDrive"):
        base = "/content/drive/MyDrive/nlbse27_runs"
    elif os.path.isdir("/content"):
        base = "/content/runs"
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            base = "/content/drive/MyDrive/nlbse27_runs"
        except Exception as e:  # noqa: BLE001
            print("Drive not mounted, saving locally:", e)
    else:
        base = "runs"
    out = os.path.join(base, run_name)
    os.makedirs(out, exist_ok=True)
    print("outputs ->", os.path.abspath(out))
    return out


def find_files(pattern, roots=None):
    """Recursive glob for `pattern` (e.g. 'teacher_*.npz') under the usual output/input roots.
    On Kaggle, attach the earlier notebooks' outputs as inputs and they are found here."""
    out = []
    for r in (roots or SEARCH_ROOTS):
        if os.path.isdir(r):
            out += glob.glob(os.path.join(r, "**", pattern), recursive=True)
    seen, uniq = set(), []
    for p in sorted(out):
        k = os.path.realpath(p)
        if k not in seen:
            seen.add(k); uniq.append(p)
    return uniq


def find_done(run_name, fname):
    """Path of `fname` written by an earlier (possibly attached) run called `run_name`, else None."""
    for p in find_files(fname):
        if os.path.basename(os.path.dirname(p)) == run_name:
            return p
    return None


def hardware():
    import platform
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"gpu": gpu, "cpu": platform.processor() or platform.machine(), "n_cpu": os.cpu_count()}


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)


# ============================================================================ text
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
MAT_TAG_RE = re.compile(r"\b(todo|fixme|xxx|hack)\b", re.I)
_WS = re.compile(r"\s+")


def comments(code):
    return " ".join(COMMENT_RE.findall(code))


def mat_tag(code):
    """The MAT labelling rule (TODO/FIXME/XXX/HACK inside a comment of `Function`)."""
    return int(bool(MAT_TAG_RE.search(comments(code))))


def normalize_ws(code):
    """Must match preprocessing/preprocess.py and the domain-tokenizer notebook."""
    return _WS.sub(" ", code).strip()


MAT_DENSE_NAMES = ["mat_tag", "mat_tag_count", "tag_todo", "tag_fixme", "tag_xxx", "tag_hack",
                   "has_comment", "n_comments", "comment_chars", "n_chars", "n_lines"]


def mat_dense(code):
    """MAT-tag and size features (no CWE-style features). Order = MAT_DENSE_NAMES."""
    found = COMMENT_RE.findall(code)
    cm = " ".join(found)
    tags = [m.lower() for m in MAT_TAG_RE.findall(cm)]
    return [int(bool(tags)), len(tags)] + [tags.count(t) for t in ["todo", "fixme", "xxx", "hack"]] + \
           [int(bool(found)), len(found), len(cm), len(code), code.count("\n") + 1]


# ============================================================================ data
def load_data(sample=0, test_sample=0, dev_frac=0.1, normalize=False):
    """Returns a dict:
      X, Y          full official train split (list[str], int8 [n,2]); indices below refer to it
      idx_tr        original row ids of the train portion (train minus dev)
      idx_dev       original row ids of the dev split (10%, stratified on the joint label,
                    random_state=0: identical to every earlier notebook when sample=0)
      Xte, Yte      public test split (scored once, at the end)
    `sample` subsamples train exactly like hybrid/train.py (rng 0), for smoke tests."""
    from datasets import load_dataset
    ds = load_dataset(DATASET)
    X = list(ds["train"]["Function"]); Y = np.array(ds["train"]["Label"], dtype=np.int8)
    Xte = list(ds["test"]["Function"]); Yte = np.array(ds["test"]["Label"], dtype=np.int8)
    if normalize:
        X = [normalize_ws(x) for x in X]; Xte = [normalize_ws(x) for x in Xte]
    pool = np.arange(len(X))
    if sample:
        pool = np.random.default_rng(0).choice(len(X), sample, replace=False)
    if test_sample:
        keep = np.random.default_rng(1).choice(len(Xte), test_sample, replace=False)
        Xte = [Xte[i] for i in keep]; Yte = Yte[keep]
    i_tr, i_dev = train_test_split(np.arange(len(pool)), test_size=dev_frac,
                                   stratify=[f"{p}{q}" for p, q in Y[pool]], random_state=0)
    d = dict(X=X, Y=Y, idx_tr=pool[i_tr], idx_dev=pool[i_dev], Xte=Xte, Yte=Yte, normalized=normalize)
    print(f"train={len(d['idx_tr'])} dev={len(d['idx_dev'])} test={len(Xte)} | "
          f"positive rate (train) {Y[d['idx_tr']].mean(0).round(4)}")
    return d


def rows(d, idx):
    return [d["X"][i] for i in idx]


def make_folds(d, n_folds=2, seed=0):
    """Fold id (0..n_folds-1) for every row of d['idx_tr'] (same order). Stratified on the joint
    label; exact duplicates after whitespace normalisation share a fold, so a teacher never
    predicts a row whose twin it was trained on."""
    idx = d["idx_tr"]
    keys = [hashlib.md5(normalize_ws(d["X"][i]).encode("utf-8", "replace")).hexdigest() for i in idx]
    _, groups = np.unique(keys, return_inverse=True)
    joint = np.array([f"{p}{q}" for p, q in d["Y"][idx]])
    folds = np.full(len(idx), -1, dtype=np.int8)
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(cv.split(np.zeros(len(idx)), joint, groups)):
        folds[te] = k
    assert (folds >= 0).all()
    n_dup_rows = len(idx) - len(np.unique(groups))
    print(f"folds: sizes {np.bincount(folds).tolist()} | duplicate rows grouped: {n_dup_rows} | "
          f"positive rate per fold {[d['Y'][idx[folds == k]].mean(0).round(4).tolist() for k in range(n_folds)]}")
    return folds


# ============================================================================ model
def load_tok(model_id, max_len=512):
    """AutoTokenizer, with a fallback for CodeT5(+) whose configs break on transformers>=5."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    if os.path.isdir(model_id) and os.path.exists(os.path.join(model_id, "tokenizer.json")):
        return PreTrainedTokenizerFast.from_pretrained(model_id)
    try:
        return AutoTokenizer.from_pretrained(model_id)
    except Exception as e:  # noqa: BLE001
        print("AutoTokenizer failed (", type(e).__name__, ") -> building byte-level BPE from vocab.json + merges.txt")
    return wrap_bpe(codet5_bpe(model_id), max_len)


def codet5_bpe(model_id):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer, models, pre_tokenizers
    tk = Tokenizer(models.BPE.from_file(hf_hub_download(model_id, "vocab.json"),
                                        hf_hub_download(model_id, "merges.txt")))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return tk


def wrap_bpe(tk, max_len=512):
    from tokenizers import decoders, processors
    from transformers import PreTrainedTokenizerFast
    tk.decoder = decoders.ByteLevel()
    tk.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", tk.token_to_id("<s>")), ("</s>", tk.token_to_id("</s>"))])
    return PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="</s>", bos_token="<s>",
                                   unk_token="<unk>", mask_token="<mask>", model_max_length=max_len)


def train_domain_tokenizer(texts, vocab_size=32000, min_freq=2, max_len=512):
    """Byte-level BPE trained on the given (training-portion) texts. CodeT5's special-token ids
    are kept (<pad>=0 <s>=1 </s>=2 <unk>=3 <mask>=4)."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    specials = ["<pad>", "<s>", "</s>", "<unk>", "<mask>"]
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tr = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_freq, special_tokens=specials,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tk.train_from_iterator(texts, tr, length=len(texts))
    assert [tk.token_to_id(s) for s in specials] == [0, 1, 2, 3, 4]
    return wrap_bpe(tk, max_len)


def fvt_embeddings(old_emb, old_tk, new_tok):
    """Fast Vocabulary Transfer: copy rows of identical tokens, average old sub-pieces otherwise."""
    import torch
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
    print(f"FVT: {n[0]} copied, {n[1]} averaged from sub-pieces, {n[2]} fallback (global mean)")
    return W


def is_t5(model_id):
    return "t5" in model_id.lower()


def truncate_layers(enc, n):
    """Keep the first n transformer layers (T5 encoder, BERT/RoBERTa)."""
    import torch.nn as nn
    if hasattr(enc, "encoder") and hasattr(enc.encoder, "block"):          # T5EncoderModel
        enc.encoder.block = nn.ModuleList(list(enc.encoder.block)[:n])
        enc.config.num_layers = n
    elif hasattr(enc, "encoder") and hasattr(enc.encoder, "layer"):        # BERT / RoBERTa
        enc.encoder.layer = nn.ModuleList(list(enc.encoder.layer)[:n])
        enc.config.num_hidden_layers = n
    else:
        raise ValueError("don't know how to truncate this encoder")


def n_layers(enc):
    return len(enc.encoder.block) if hasattr(enc.encoder, "block") else len(enc.encoder.layer)


def build_encoder(model_id):
    """Hub id or a local save_pretrained() folder (e.g. a kd6 student's encoder/)."""
    from transformers import AutoConfig, AutoModel, T5EncoderModel
    t5 = (AutoConfig.from_pretrained(model_id).model_type == "t5") if os.path.isdir(model_id) else is_t5(model_id)
    return T5EncoderModel.from_pretrained(model_id) if t5 else AutoModel.from_pretrained(model_id)


def make_classifier(encoder, dropout=0.1):
    """Encoder -> mean pooling -> Dropout-Linear(h,h)-GELU-Dropout-Linear(h,2).
    State-dict keys (encoder.*, head.*) match the earlier CodeT5-small / UniXcoder notebooks,
    so their model.pt checkpoints load directly."""
    import torch.nn as nn

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            h = encoder.config.hidden_size if hasattr(encoder.config, "hidden_size") else encoder.config.d_model
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(h, h), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(h, 2))

        def forward(self, input_ids, attention_mask):
            hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).to(hs.dtype)
            return self.head((hs * m).sum(1) / m.sum(1).clamp(min=1))

    return Classifier()


# ============================================================================ batching
def pretokenize(tok, texts, max_len, bs=4096):
    out = []
    for s in range(0, len(texts), bs):
        out += tok(texts[s:s + bs], truncation=True, max_length=max_len)["input_ids"]
    return out


def collate(seqs, ids, pad_id, device, pad_to=None):
    import torch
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
def kd_loss(z_s, y, z_t=None, alpha=(1.0, 1.0), T=2.0, pos_weight=(1.0, 1.0)):
    """Per-task Bernoulli distillation; each output is an independent sigmoid.
        L_task = a * BCE(z_s, y) + (1 - a) * T^2 * BCE(sigmoid(z_s/T), sigmoid(z_t/T))
    averaged over the two tasks. Rows whose teacher logit is NaN get the hard loss only.
    With z_t=None (or alpha=1) this is exactly the earlier notebooks' BCE."""
    import torch
    import torch.nn.functional as F
    pw = torch.tensor(pos_weight, dtype=z_s.dtype, device=z_s.device)
    hard = F.binary_cross_entropy_with_logits(z_s, y, pos_weight=pw, reduction="none")
    if z_t is None:
        return hard.mean()
    a = torch.tensor(alpha, dtype=z_s.dtype, device=z_s.device).expand_as(hard)
    ok = ~torch.isnan(z_t)
    zt = torch.where(ok, z_t, torch.zeros_like(z_t))
    soft = F.binary_cross_entropy_with_logits(z_s / T, torch.sigmoid(zt / T), reduction="none") * T * T
    a = torch.where(ok, a, torch.ones_like(a))
    return (a * hard + (1 - a) * soft).mean()


def train_classifier(model, seqs_tr, Ytr, seqs_dev, Ydev, pad_id, device, amp, out, *,
                     epochs=5, bs=32, micro_bs=None, lr=1e-4, head_lr=1e-3, emb_lr=None, warmup=0.06,
                     evals_per_epoch=4, seed=0, Ztr=None, alpha=(1.0, 1.0), T=2.0, pos_weight=(1.0, 1.0),
                     max_steps=0, resume=True, log_every=50):
    """Resumable training loop. Selects the checkpoint with the best dev mean F1 (dev-tuned
    thresholds); writes out/model.pt, out/best.json, and out/last.pt at every evaluation.
    Ztr: teacher logits aligned with seqs_tr (or None for labels only)."""
    import torch
    from transformers import get_linear_schedule_with_warmup
    micro_bs = micro_bs or bs
    emb_params = []
    if emb_lr:
        emb_params = [model.encoder.get_input_embeddings().weight]
    emb_ids = {id(p) for p in emb_params}
    groups = [{"params": [p for p in model.encoder.parameters() if id(p) not in emb_ids], "lr": lr,
               "weight_decay": 0.01},
              {"params": model.head.parameters(), "lr": head_lr, "weight_decay": 0.01}]
    if emb_params:
        groups.append({"params": emb_params, "lr": emb_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    len_tr = np.array([len(s) for s in seqs_tr]); len_dev = np.array([len(s) for s in seqs_dev])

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

    print(f"{steps_per_epoch} steps/epoch, {total} total steps, KD={'on' if Zt is not None else 'off'} "
          f"alpha={alpha} T={T}")
    t0, step0 = time.time(), step
    model.train()
    while step < total:
        ep, offset = divmod(step, steps_per_epoch)
        for ids in epoch_batches(ep)[offset:]:
            for s in range(0, len(ids), micro_bs):
                mids = ids[s:s + micro_bs]
                ii, am = collate(seqs_tr, mids, pad_id, device)
                with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
                    logits = model(ii, am)
                y = Yt[mids].to(device)
                zt = None if Zt is None else Zt[mids].to(device)
                loss = kd_loss(logits.float(), y, zt, alpha, T, pos_weight) * (len(mids) / len(ids))
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            step += 1
            if step % log_every == 0:
                el = (time.time() - t0) / (step - step0)
                print(f"step {step}/{total} ep {ep + 1} loss {loss.item() * len(ids) / len(mids):.4f} "
                      f"{el:.2f}s/step eta {(total - step) * el / 60:.0f}min", flush=True)
            if step % eval_every == 0 or step == total:
                Pdev = sigmoid(predict_logits(model, seqs_dev, pad_id, device, amp))
                thr = best_thresholds(Ydev, Pdev); r = scores(Ydev, Pdev, thr); f = r["Average"]["f1"]
                log.append({"step": step, "dev": r, "thr": thr, "elapsed_min": (time.time() - t0) / 60})
                print(f"[dev] step {step}: vuln F1 {r['Vulnerability']['f1']:.4f} MAT F1 {r['MAT']['f1']:.4f} "
                      f"mean {f:.4f} thr {thr}", flush=True)
                if f > best:
                    best = f
                    torch.save(model.state_dict(), f"{out}/model.pt")
                    save_json({"thresholds": thr, "step": step, "dev": r}, f"{out}/best.json")
                save_last()
            if step >= total:
                break
    print(f"training done ({(time.time() - t0) / 60:.1f} min this session), best dev mean F1 {best:.4f}")
    model.load_state_dict(torch.load(f"{out}/model.pt", map_location=device))
    return best, log


def predict_logits(model, seqs, pad_id, device, amp, bs=64):
    import torch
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


# ============================================================================ teachers
def save_teacher(path, name, fold, idx_oof, z_oof, idx_dev, z_dev, z_test=None, meta=None):
    """One file per (teacher, fold): logits on the held-out fold (original train-row ids), on dev,
    and optionally on the public test split."""
    np.savez_compressed(path, name=name, fold=fold, idx_oof=np.asarray(idx_oof), z_oof=np.asarray(z_oof, np.float32),
                        idx_dev=np.asarray(idx_dev), z_dev=np.asarray(z_dev, np.float32),
                        z_test=np.zeros((0, 2), np.float32) if z_test is None else np.asarray(z_test, np.float32),
                        meta=json.dumps(meta or {}))
    print("saved", path)


def load_teacher_files(paths):
    """{name: {fold: npz-dict}}; later files for the same (name, fold) win."""
    out = {}
    for p in paths:
        f = dict(np.load(p, allow_pickle=False))
        name, fold = str(f["name"]), int(f["fold"])
        out.setdefault(name, {})[fold] = f
        print(f"teacher {name} fold {fold}: oof {len(f['idx_oof'])} dev {len(f['idx_dev'])}  <- {p}")
    return out


def fit_temperature(z, y):
    """Scalar temperature minimising NLL of sigmoid(z / T) on y."""
    from scipy.optimize import minimize_scalar
    z = np.asarray(z, np.float64); y = np.asarray(y, np.float64)

    def nll(logT):
        p = np.clip(sigmoid(z / np.exp(logT)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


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


def nll(Y, P):
    return [float(log_loss(Y[:, j], np.clip(P[:, j], 1e-7, 1 - 1e-7), labels=[0, 1])) for j in range(2)]


def score_table(res):
    import pandas as pd
    return pd.DataFrame(res).T[["accuracy", "precision", "recall", "f1"]].round(4)


def regex_or(P, texts):
    """MAT post-processing: the tag regex has precision 1.000, so MAT prob = max(model, regex)."""
    P = np.array(P, dtype=np.float64, copy=True)
    P[:, 1] = np.maximum(P[:, 1], [mat_tag(t) for t in texts])
    return P


def composite(f1, runtime_s, gflops):
    return (0.6 * f1 + 0.2 * max((MAX_RUNTIME - runtime_s) / MAX_RUNTIME, 0)
            + 0.2 * max((MAX_GFLOPS - gflops) / MAX_GFLOPS, 0))


def paired_bootstrap(Y, Pa, thra, Pb, thrb, n=2000, seed=0):
    """Mean-F1 difference (a - b) on the same rows, resampled with replacement. Thresholds are
    held fixed (they were chosen on this split, so both sides share that optimism)."""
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
def benchmark_classifier(model, tok, texts, max_len, device, amp, padding="dynamic", bs=64, reps=10,
                         normalize=False):
    """Official-style measurement: per batch, the profiler and `reps` forward passes sit inside the
    timed region; runtime and GFLOPs are summed over batches and averaged over reps.
    padding='dynamic': length-sorted batches padded per batch (our inference);
    padding='max': every input padded to max_len in original order (the baseline notebook's way).
    Returns (probs in original order, runtime_s, gflops)."""
    import torch
    X = [normalize_ws(t) for t in texts] if normalize else list(texts)
    seqs = pretokenize(tok, X, max_len)
    order = (np.argsort(-np.array([len(s) for s in seqs]), kind="stable") if padding == "dynamic"
             else np.arange(len(seqs)))
    pad = tok.pad_token_id
    model.eval()
    probs = np.zeros((len(X), 2), np.float32)
    tt, tf = 0.0, 0.0
    for s in range(0, len(order), bs):
        ids = order[s:s + bs]
        ii, am = collate(seqs, ids, pad, device, pad_to=max_len if padding == "max" else None)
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


# ============================================================================ combining teachers
def _task_feats(Zs, regex, j, T):
    cols = [Z[:, j] / t for Z, t in zip(Zs, T)]
    if j == 1 and regex is not None:
        cols.append(np.asarray(regex, np.float64))
    return np.stack(cols, 1)


def combine_fit(Zs, regex, Y, method="stack"):
    """Zs: list of teacher logit arrays [n,2] on the same rows; regex: MAT tag flags [n] (or None).
    method 'avg'  : mean of temperature-calibrated logits (regex not used; regex_or is applied at
                    prediction time anyway)
    method 'stack': per-task logistic regression on calibrated logits (+ regex flag for MAT)."""
    from sklearn.linear_model import LogisticRegression
    params = {"method": method, "T": [], "lr": []}
    for j in range(2):
        T = [fit_temperature(Z[:, j], Y[:, j]) for Z in Zs]
        params["T"].append(T)
        if method == "stack":
            F = _task_feats(Zs, regex, j, T)
            if len(np.unique(Y[:, j])) < 2:   # degenerate (tiny smoke-test splits): plain average
                params["lr"].append({"coef": [1 / len(Zs)] * len(Zs) + [0.0] * (F.shape[1] - len(Zs)),
                                     "intercept": 0.0})
                continue
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(F, Y[:, j])
            params["lr"].append({"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])})
    return params


def combine_apply(params, Zs, regex):
    out = np.zeros((len(Zs[0]), 2))
    for j in range(2):
        T = params["T"][j]
        if params["method"] == "avg":
            out[:, j] = np.mean([Z[:, j] / t for Z, t in zip(Zs, T)], 0)
        else:
            c = params["lr"][j]
            out[:, j] = _task_feats(Zs, regex, j, T) @ np.asarray(c["coef"]) + c["intercept"]
    return out


def combine_crossfit(Zs, regex, Y, method, groups=None, n_splits=2, seed=0):
    """Out-of-fold combined logits on the given (dev) rows, so candidates are compared honestly."""
    from sklearn.model_selection import GroupKFold
    groups = np.arange(len(Y)) if groups is None else groups
    # split groups, stratified on the (rare) MAT label so every part has positives
    ug, first = np.unique(groups, return_index=True)
    rng = np.random.default_rng(seed)
    gid = {}
    for lab in np.unique(Y[first, 1]):
        gs = rng.permutation(ug[Y[first, 1] == lab])
        gid.update({g: i % n_splits for i, g in enumerate(gs)})
    split = np.array([gid[g] for g in groups])
    out = np.zeros((len(Y), 2))
    for k in range(n_splits):
        tr, te = split != k, split == k
        p = combine_fit([Z[tr] for Z in Zs], None if regex is None else regex[tr], Y[tr], method)
        out[te] = combine_apply(p, [Z[te] for Z in Zs], None if regex is None else regex[te])
    return out


def eval_logits(Y, Z, texts=None, regex=None):
    """Mean F1 with dev-tuned thresholds (after regex_or for MAT) + per-task NLL of the raw logits."""
    P = sigmoid(Z)
    nl = nll(Y, P)
    if regex is not None:
        P = P.copy(); P[:, 1] = np.maximum(P[:, 1], regex)
    elif texts is not None:
        P = regex_or(P, texts)
    thr = best_thresholds(Y, P)
    r = scores(Y, P, thr)
    return dict(vuln_f1=r["Vulnerability"]["f1"], mat_f1=r["MAT"]["f1"], mean_f1=r["Average"]["f1"],
                nll_vuln=nl[0], nll_mat=nl[1], thr=thr)


# ============================================================================ sparse linear models
def csr_to_torch(X):
    import torch
    X = X.tocsr()
    return torch.sparse_csr_tensor(torch.from_numpy(X.indptr.astype(np.int64)),
                                   torch.from_numpy(X.indices.astype(np.int64)),
                                   torch.from_numpy(X.data.astype(np.float32)), size=X.shape)


def train_sparse_linear(Xtr, Ytr, Xdev, Ydev, Ztr=None, alpha=(1.0, 1.0), T=2.0, epochs=10, bs=512, lr=3e-2,
                        l2=1e-7, seed=0, dev_texts=None, verbose=True):
    """One sparse linear layer -> 2 logits, Adam, optional distillation (kd_loss). Keeps the epoch
    with the best dev mean F1 (regex_or applied when dev_texts is given). Returns (W, b, log)."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    prior = np.clip(Ytr.mean(0), 1e-4, 1 - 1e-4)
    W = torch.nn.Parameter(torch.zeros(Xtr.shape[1], 2))
    b = torch.nn.Parameter(torch.tensor(np.log(prior / (1 - prior)), dtype=torch.float32))
    opt = torch.optim.Adam([W, b], lr=lr)
    Yt = torch.from_numpy(Ytr.astype(np.float32))
    Zt = None if Ztr is None else torch.from_numpy(np.asarray(Ztr, np.float32))
    Xd = csr_to_torch(Xdev)
    best, best_state, log = -1, None, []
    for ep in range(epochs):
        t0 = time.time(); tot = 0.0
        order = rng.permutation(Xtr.shape[0])
        for s in range(0, len(order), bs):
            idx = np.sort(order[s:s + bs])
            z = csr_to_torch(Xtr[idx]) @ W + b
            loss = kd_loss(z, Yt[idx], None if Zt is None else Zt[idx], alpha, T) + l2 * (W ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        with torch.no_grad():
            Pdev = sigmoid((Xd @ W + b).numpy())
        if dev_texts is not None:
            Pdev = regex_or(Pdev, dev_texts)
        thr = best_thresholds(Ydev, Pdev); r = scores(Ydev, Pdev, thr)
        log.append(dict(epoch=ep + 1, loss=tot / Xtr.shape[0], dev=r, thr=thr))
        if verbose:
            print(f"epoch {ep + 1}: loss {tot / Xtr.shape[0]:.4f} | dev vuln {r['Vulnerability']['f1']:.4f} "
                  f"MAT {r['MAT']['f1']:.4f} mean {r['Average']['f1']:.4f} thr {thr} ({time.time() - t0:.0f}s)",
                  flush=True)
        if r["Average"]["f1"] > best:
            best = r["Average"]["f1"]; best_state = (W.detach().clone(), b.detach().clone())
    return best_state[0], best_state[1], log


def sparse_logits(W, b, X, bs=8192):
    import torch
    with torch.no_grad():
        return np.vstack([(csr_to_torch(X[s:s + bs]) @ W + b).numpy() for s in range(0, X.shape[0], bs)])


# ============================================================================ student results
def save_student_result(out, *, student, variant, seed, config, dev_probs, dev_labels, thresholds, test_scores,
                        timing, extra=None):
    """Uniform result file read by kd7_compare_students. timing: {'dynamic': {...}, 'max': {...}}
    with runtime_s and gflops measured on the public test split. extra: more keys for the file
    (e.g. kd6's scores without the regex rule)."""
    np.save(f"{out}/dev_probs.npy", np.asarray(dev_probs, np.float32))
    np.save(f"{out}/dev_labels.npy", np.asarray(dev_labels, np.int8))
    for k, t in timing.items():
        t["score"] = composite(test_scores["Average"]["f1"], t["runtime_s"], t["gflops"])
        t["score_hidden_2x"] = composite(test_scores["Average"]["f1"], 2 * t["runtime_s"], 2 * t["gflops"])
    res = dict(student=student, variant=variant, seed=seed, config=config, thresholds=thresholds,
               dev=scores(np.asarray(dev_labels), np.asarray(dev_probs), thresholds), test=test_scores,
               timing=timing, hardware=hardware(), **(extra or {}))
    save_json(res, f"{out}/student_result.json")
    print(f"[{student}/{variant}/seed{seed}] test mean F1 {test_scores['Average']['f1']:.4f} | " + " | ".join(
        f"{k}: {t['runtime_s']:.1f}s {t['gflops']:,.0f} GFLOPs score {t['score']:.4f}" for k, t in timing.items()))
    return res


def restore_last(out):
    """Kaggle: a new session starts with an empty /kaggle/working. If an earlier session's output
    is attached as input, copy its last.pt (and best files) into `out` so training resumes."""
    import shutil
    if os.path.exists(f"{out}/last.pt"):
        return
    run = os.path.basename(os.path.normpath(out))
    for p in find_files("last.pt"):
        if os.path.basename(os.path.dirname(p)) == run and os.path.realpath(os.path.dirname(p)) != os.path.realpath(out):
            for f in ["last.pt", "model.pt", "best.json"]:
                src = os.path.join(os.path.dirname(p), f)
                if os.path.exists(src):
                    shutil.copy(src, os.path.join(out, f))
            print("restored checkpoint from", os.path.dirname(p))
            return
