# Hybrid wide-and-deep model

One model and one forward pass produce two logits, `[weakness, MAT]`:

```text
                ┌─ small code encoder (CodeBERTa-small, 6 layers) ─ MLP ─┐
Function text ──┤                                                        (+)─> 2 logits
                └─ TF-IDF (code tokens + comment text) ─ sparse linear ──┘
```

Why this design: the CPU probe (`probes/lexical_knn_probe.py`) showed that TF-IDF + logistic
regression already **beats CodeBERT on MAT (0.920 vs 0.881 F1)** but trails it on
vulnerability (0.828 vs 0.939). The wide branch covers MAT almost for free, and the encoder's
compute goes to vulnerability. The encoder has 6 layers instead of 12, and inference pads per
length-sorted batch, so GFLOPs should be well below the baseline. Note that the baseline sits
near the 3M-GFLOP cap on the public test split.

Training safeguards:
- **Wide-branch dropout** (`--wide_drop 0.3`): drops the TF-IDF path for 30% of samples.
- **Deep-only auxiliary loss** (`--aux 0.5`): makes the encoder learn on its own, so it can't
  just let the TF-IDF branch memorise the training set.
- Checkpoints and per-task thresholds are selected on a 10% dev split carved from train. The
  public test split is scored once.

## Run on Colab (T4)

```bash
git clone <this repo> && cd code-comment-classification
pip install -q datasets scikit-learn transformers joblib
python hybrid/train.py --out runs/codeberta6 --epochs 3 --bs 32
python hybrid/evaluate.py --run runs/codeberta6 --padding dynamic
python hybrid/evaluate.py --run runs/codeberta6 --padding max   # official-style padding
```

Useful variants:

| Goal | Flags |
|---|---|
| Cheaper encoder | `--layers 4` |
| Shorter inputs | `--max_len 384` |
| Stronger encoder | `--encoder microsoft/unixcoder-base --layers 6` |
| More MAT recall | `--mat_pos_weight 3` |
| Add char n-grams to the wide branch | `--char_max 300000` (needs more RAM) |

Each run writes `results.json` (dev log, thresholds, public-test metrics), `model.pt`, the
tokenizer and `lexical.joblib`. `evaluate.py` adds runtime, GFLOPs and the composite score.
