"""Structured width pruning of a T5 encoder by first-order Taylor importance."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import collate


def taylor_importance(clf, seqs, Y, pad_id, device, n_batches=200, bs=32, seed=0):
    """Per random train batch, s_group = (sum over the group's weights of w * dL/dw)^2, summed over batches
    (the squared first-order estimate of the loss change when the group is zeroed).
      ffn[l, j]  FFN neuron j of block l (row j of wi, column j of wo)
      head[h]    head h summed over all blocks; heads are pruned with the SAME set in every block because
                 T5 computes the relative position bias once (block 0) and every block reuses it.
    fp32, dropout off."""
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
        F.binary_cross_entropy_with_logits(clf(ii, am).float(), Yt[ids].to(device)).backward()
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
    """In place: keep the `d_ff` most important FFN neurons of every block and the `n_heads` most important
    heads (same set in every block). Widths stay uniform, so config.d_ff / num_heads describe the result
    and save_pretrained / from_pretrained just work. Returns the kept indices."""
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
