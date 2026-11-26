"""Dataset loading, whitespace normalisation, the dev split and batching."""

import os
import re

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .config import DATASET

_WS = re.compile(r"\s+")


def normalize_ws(code):
    """Collapse every run of whitespace to one space. The domain tokenizer is trained on this text and
    carries the same normaliser inside (tokenizer.attach_ws_normalizer), so raw text works at inference."""
    return _WS.sub(" ", code).strip()


def load_data(data_dir="", sample=0, test_sample=0, dev_frac=0.1):
    """Official train / test (= public validation split) from the Hub, whitespace-normalised.

    Returns dict X, Y (full train), idx_tr / idx_dev (row ids; dev = `dev_frac` stratified on the joint
    label with random_state=0, the split every reported result uses), Xte, Yte.
    data_dir: optional `datasets.load_from_disk` folder with the same columns (offline use).
    sample / test_sample: subsample sizes for smoke tests (0 = everything)."""
    if data_dir and os.path.isdir(data_dir):
        from datasets import load_from_disk
        ds = load_from_disk(data_dir)
    else:
        from datasets import load_dataset
        ds = load_dataset(DATASET)
    X = [normalize_ws(x) for x in ds["train"]["Function"]]
    Y = np.array(list(ds["train"]["Label"]), dtype=np.int8)
    Xte = [normalize_ws(x) for x in ds["test"]["Function"]]
    Yte = np.array(list(ds["test"]["Label"]), dtype=np.int8)
    pool = np.arange(len(X))
    if sample:
        pool = np.random.default_rng(0).choice(len(X), sample, replace=False)
    if test_sample:
        keep = np.random.default_rng(1).choice(len(Xte), test_sample, replace=False)
        Xte, Yte = [Xte[i] for i in keep], Yte[keep]
    i_tr, i_dev = train_test_split(np.arange(len(pool)), test_size=dev_frac,
                                   stratify=[f"{p}{q}" for p, q in Y[pool]], random_state=0)
    d = dict(X=X, Y=Y, idx_tr=pool[i_tr], idx_dev=pool[i_dev], Xte=Xte, Yte=Yte)
    print(f"train={len(d['idx_tr'])} dev={len(d['idx_dev'])} validation(test)={len(Xte)} | "
          f"positive rate (train) {Y[d['idx_tr']].mean(0).round(4)}")
    return d


def rows(d, idx):
    return [d["X"][i] for i in idx]


def pretokenize(tok, texts, max_len, bs=4096):
    """Token id lists (no padding), cut to max_len like the tokenizer does."""
    out = []
    for s in range(0, len(texts), bs):
        out += tok(texts[s:s + bs], truncation=True, max_length=max_len)["input_ids"]
    return out


def collate(seqs, ids, pad_id, device, pad_to=None):
    """Right-padded (input_ids, attention_mask) for the rows `ids` of `seqs`."""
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
    """Training batches: shuffle, sort within mega-chunks of 50 batches by length (less padding), shuffle batches."""
    idx = rng.permutation(len(lengths)); batches = []
    for s in range(0, len(idx), bs * mega):
        chunk = idx[s:s + bs * mega]
        chunk = chunk[np.argsort(-lengths[chunk], kind="stable")]
        batches += [chunk[i:i + bs] for i in range(0, len(chunk), bs)]
    rng.shuffle(batches)
    return batches
