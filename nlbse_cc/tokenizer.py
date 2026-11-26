"""Domain tokenizer: 32k byte-level BPE trained on the training functions, with the whitespace normaliser
built in, plus Fast Vocabulary Transfer (FVT) of CodeT5-small's embeddings onto it."""

import os
import shutil
import tempfile

import numpy as np
import torch

from .config import BASE_ID
from .data import _WS, normalize_ws

SPECIALS = ["<pad>", "<s>", "</s>", "<unk>", "<mask>"]   # CodeT5's ids 0..4 are kept


def _py_ws_class():
    """Oniguruma character class matching exactly what Python's `\\s` matches, so the tokenizer's
    normaliser and normalize_ws() agree character for character."""
    chars = [c for c in range(0x110000) if _WS.fullmatch(chr(c))]
    return "[" + "".join(f"\\x{{{c:x}}}" for c in chars) + "]+"


def attach_ws_normalizer(tok):
    """Puts normalize_ws() inside tokenizer.json: raw clang-formatted text and pre-normalised text give
    the same ids (the official evaluation feeds the raw `Function` column). Idempotent."""
    from tokenizers import Regex, normalizers
    bt = tok.backend_tokenizer
    probe = " \t a \n\n b\x1c "
    if bt.normalizer is not None and bt.normalizer.normalize_str(probe) == normalize_ws(probe):
        return tok
    ours = [normalizers.Replace(Regex(_py_ws_class()), " "), normalizers.Strip()]
    bt.normalizer = normalizers.Sequence(ours + ([bt.normalizer] if bt.normalizer is not None else []))
    return tok


def check_tokenizer_normalizes(tok, texts, n=2000, seed=0):
    """Rows (of a sample) whose ids differ between raw and normalize_ws() text. Must be 0."""
    ids = np.random.default_rng(seed).choice(len(texts), min(n, len(texts)), replace=False)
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
    """Byte-level BPE on `texts` (normalised TRAIN rows only, never dev/test), `<s> $A </s>` template.
    Saved atomically to out_dir; returns the loaded tokenizer."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tr = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_freq, special_tokens=SPECIALS,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tk.train_from_iterator(texts, tr, length=len(texts))
    assert [tk.token_to_id(s) for s in SPECIALS] == [0, 1, 2, 3, 4]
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
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp, out_dir)
    return load_tok(out_dir)


def codet5_bpe(model_id=BASE_ID):
    """CodeT5's original byte-level BPE (source vocabulary for FVT)."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer, models, pre_tokenizers
    tk = Tokenizer(models.BPE.from_file(hf_hub_download(model_id, "vocab.json"),
                                        hf_hub_download(model_id, "merges.txt")))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return tk


def fvt_embeddings(old_emb, old_tk, new_tok):
    """Fast Vocabulary Transfer: copy the row of an identical token, else average its old sub-pieces."""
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
