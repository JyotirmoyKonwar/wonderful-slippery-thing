"""Hybrid wide-and-deep multitask model for NLBSE'27 code classification.

One model, one forward pass, two logits [weakness, MAT]:

    logits = deep_head(encoder(function)[CLS])  +  wide(tfidf(function))

* deep: a small pretrained code encoder (optionally truncated to its first N layers)
  -> MLP -> 2 logits. Carries most of the vulnerability signal.
* wide: a linear layer over sparse TF-IDF features of the same function (code tokens
  + comment text). Carries most of the MAT/SATD signal at negligible cost.

Both branches see only the `Function` text, as the competition rules require.
"""

import re

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel

COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
TOKEN_RE = r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|&&|\|\||[^\sA-Za-z0-9_]"


def comments(code: str) -> str:
    return " ".join(COMMENT_RE.findall(code))


class LexicalFeatures:
    """TF-IDF feature extractor (preprocessing for the wide branch)."""

    def __init__(self, code_max=200_000, comment_max=50_000, char_max=0):
        self.vecs = {
            "code": TfidfVectorizer(token_pattern=TOKEN_RE, lowercase=False, ngram_range=(1, 2),
                                    min_df=3, max_features=code_max, sublinear_tf=True,
                                    dtype=np.float32),
            "comment": TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                                       max_features=comment_max, sublinear_tf=True,
                                       dtype=np.float32),
        }
        if char_max:
            self.vecs["char"] = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                                                max_features=char_max, sublinear_tf=True,
                                                dtype=np.float32)

    def _inputs(self, X):
        C = [comments(x) for x in X]
        return {"code": X, "comment": C, "char": X}

    def fit_transform(self, X):
        d = self._inputs(X)
        return sp.hstack([v.fit_transform(d[k]) for k, v in self.vecs.items()]).tocsr()

    def transform(self, X):
        d = self._inputs(X)
        return sp.hstack([v.transform(d[k]) for k, v in self.vecs.items()]).tocsr()

    @property
    def dim(self):
        return sum(len(v.vocabulary_) for v in self.vecs.values())


def csr_to_torch(X: sp.csr_matrix, device) -> torch.Tensor:
    X = X.tocoo()
    idx = torch.from_numpy(np.vstack([X.row, X.col]).astype(np.int64))
    val = torch.from_numpy(X.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, val, X.shape).coalesce().to(device)


def _truncate_layers(encoder: nn.Module, n: int):
    """Keep only the first n transformer layers (works for BERT/RoBERTa and ModernBERT)."""
    for holder, attr in [(getattr(encoder, "encoder", None), "layer"), (encoder, "layers")]:
        if holder is not None and hasattr(holder, attr):
            layers = getattr(holder, attr)
            setattr(holder, attr, nn.ModuleList(list(layers)[:n]))
            encoder.config.num_hidden_layers = n
            return
    raise ValueError("don't know how to truncate this encoder")


class HybridModel(nn.Module):
    def __init__(self, encoder_name: str, wide_dim: int, num_layers: int = 0,
                 dropout: float = 0.1, n_labels: int = 2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        if num_layers:
            _truncate_layers(self.encoder, num_layers)
        h = self.encoder.config.hidden_size
        self.deep_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(h, h), nn.GELU(),
                                       nn.Dropout(dropout), nn.Linear(h, n_labels))
        # Wide branch: sparse linear layer, zero-initialised so training starts from the deep model.
        self.wide_w = nn.Parameter(torch.zeros(wide_dim, n_labels))
        self.wide_b = nn.Parameter(torch.zeros(n_labels))

    def deep_logits(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.deep_head(out.last_hidden_state[:, 0])

    def wide_logits(self, wide_x):
        with torch.autocast(device_type=wide_x.device.type, enabled=False):
            return torch.sparse.mm(wide_x, self.wide_w) + self.wide_b

    def forward(self, input_ids, attention_mask, wide_x, wide_keep=None):
        """Returns (fused_logits, deep_logits). `wide_keep` (B,1) masks the wide branch per
        sample during training (branch dropout) so the encoder cannot lean on it entirely."""
        deep = self.deep_logits(input_ids, attention_mask).float()
        wide = self.wide_logits(wide_x)
        if wide_keep is not None:
            wide = wide * wide_keep
        return deep + wide, deep
