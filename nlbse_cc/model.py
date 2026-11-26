"""The classifier: T5 encoder -> masked mean pooling -> MLP -> 2 logits [vulnerability, SATD]."""

import json
import os

import torch
import torch.nn as nn

from .config import BASE_ID
from .tokenizer import codet5_bpe, fvt_embeddings, load_tok
from .utils import save_json


def build_encoder(path_or_id):
    from transformers import T5EncoderModel
    return T5EncoderModel.from_pretrained(path_or_id)


def truncate_layers(enc, n):
    """Keep the first n T5 blocks (block 0 owns the relative position bias, so it is always kept)."""
    assert 1 <= n <= len(enc.encoder.block), (n, len(enc.encoder.block))
    enc.encoder.block = nn.ModuleList(list(enc.encoder.block)[:n])
    enc.config.num_layers = n


class Classifier(nn.Module):
    """Encoder -> masked mean pooling -> Dropout-Linear(h,h)-GELU-Dropout-Linear(h,2)."""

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


def init_from_codet5(tok, layers, base_id=BASE_ID):
    """Stage-1 start point: the first `layers` blocks of CodeT5-small, embeddings moved onto the
    domain tokenizer with FVT, fresh head."""
    model = Classifier(build_encoder(base_id))
    truncate_layers(model.encoder, layers)
    W = fvt_embeddings(model.encoder.get_input_embeddings().weight.data.clone(), codet5_bpe(base_id), tok)
    emb = nn.Embedding(W.shape[0], W.shape[1]); emb.weight.data.copy_(W)
    model.encoder.set_input_embeddings(emb)
    model.encoder.config.vocab_size = W.shape[0]
    return model


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- export / load
def export_model(out_dir, clf, tok, cfg):
    """out_dir/{encoder/, head.pt, tokenizer/, model_config.json}: everything inference needs.
    cfg must hold `max_len` and `thresholds`."""
    os.makedirs(out_dir, exist_ok=True)
    clf.encoder.save_pretrained(os.path.join(out_dir, "encoder"))
    tok.save_pretrained(os.path.join(out_dir, "tokenizer"))
    torch.save(clf.head.state_dict(), os.path.join(out_dir, "head.pt"))
    save_json(cfg, os.path.join(out_dir, "model_config.json"))
    print("exported ->", out_dir)
    return out_dir


def load_model(export_dir, device="cpu"):
    """Loads an exported model folder (or a run folder containing `export/`).
    Returns (classifier in eval mode, tokenizer, cfg dict)."""
    ex = os.path.join(export_dir, "export") if os.path.isdir(os.path.join(export_dir, "export")) else export_dir
    with open(os.path.join(ex, "model_config.json")) as f:
        cfg = json.load(f)
    clf = Classifier(build_encoder(os.path.join(ex, "encoder")))
    clf.head.load_state_dict(torch.load(os.path.join(ex, "head.pt"), map_location="cpu"))
    return clf.to(device).eval(), load_tok(os.path.join(ex, "tokenizer")), cfg
