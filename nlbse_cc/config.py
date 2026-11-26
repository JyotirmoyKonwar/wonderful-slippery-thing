"""The recipe of the final model `L4_prune_f512_h8_s0` (validation F1 0.9390, T4 score 0.9541).

Every number here is the one the submitted model was trained with. Change them only to experiment.
"""

from dataclasses import asdict, dataclass, field, replace

DATASET = "NLBSE/nlbse27-code-comment-classification"
BASE_ID = "Salesforce/codet5-small"
TASKS = ["Vulnerability", "MAT"]          # MAT = self-admitted technical debt (SATD)
MAX_RUNTIME, MAX_GFLOPS = 1000, 3_000_000  # competition score normalisers


@dataclass
class StageConfig:
    """One training stage (optimiser + schedule)."""
    epochs: int
    lr: float          # encoder blocks
    head_lr: float     # classification head
    emb_lr: float      # embedding table
    batch_size: int = 32
    warmup: float = 0.06
    evals_per_epoch: int = 4


@dataclass
class Config:
    seed: int = 0
    dev_frac: float = 0.1              # stratified dev split carved from `train` (random_state=0)
    max_len: int = 512                 # tokens per function (longer inputs are cut, keeping </s>)

    # domain tokenizer: byte-level BPE trained on the train rows only
    vocab_size: int = 32000
    min_freq: int = 2

    # stage 1 ("S3"): first `layers` blocks of CodeT5-small + FVT embeddings, labels-only BCE
    layers: int = 4
    stage1: StageConfig = field(default_factory=lambda: StageConfig(epochs=5, lr=1e-4, head_lr=1e-3, emb_lr=5e-4))

    # stage 2: structured width pruning of S3 (Taylor importance) + recovery fine-tune at half LR
    d_ff: int = 512                    # FFN neurons kept per block (CodeT5-small: 2048)
    n_heads: int = 8                   # attention heads kept (8 = no head pruning)
    prune_batches: int = 200           # train batches of 32 used to score importance
    stage2: StageConfig = field(default_factory=lambda: StageConfig(epochs=3, lr=5e-5, head_lr=5e-4, emb_lr=2.5e-4))

    # smoke test: tiny subsample, short sequences, a few steps (pipeline check only, not a real model)
    smoke: bool = False

    def to_dict(self):
        return asdict(self)

    def smoke_version(self):
        return replace(self, smoke=True, max_len=128, vocab_size=2000, prune_batches=4)
