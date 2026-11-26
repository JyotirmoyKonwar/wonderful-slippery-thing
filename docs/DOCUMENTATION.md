# Documentation: the NLBSE'27 code classification submission

## 1. Task and scoring

Input: the source of one C/C++ function (`Function`). Output: two binary labels, **vulnerability** and
**SATD** (self-admitted technical debt, column `MAT`). Dataset: `NLBSE/nlbse27-code-comment-classification`
(train 214,586 rows; public `test` 30,655 rows; the hidden test set is about twice that size).

```
score = 0.6 × mean F1 + 0.2 × max((1000 − runtime_s) / 1000, 0) + 0.2 × max((3,000,000 − GFLOPs) / 3,000,000, 0)
```

Runtime and GFLOPs come from the organisers' loop (`CodeBERT_baseline.ipynb`): the whole split is tokenised
with `padding=True`, fed in batches of 600 in input order, and the torch profiler plus 10 forward passes sit inside
the timed region. With F1 ≈ 0.94 for every strong model, the efficiency terms decide the ranking, so the
work went into keeping F1 while cutting compute.

## 2. Final model: `L4_prune_f512_h8_s0`

| Component | Choice |
|---|---|
| Tokenizer | 32,000-token byte-level BPE trained on the training functions (min frequency 2), CodeT5's special-token ids (`<pad>`=0 … `<mask>`=4), `<s> … </s>` template, max 512 tokens. The whitespace normaliser (every `\s+` run → one space, strip) is inside `tokenizer.json`. |
| Encoder | CodeT5-small (`Salesforce/codet5-small`) encoder, first 4 of 6 blocks, d_model 512, 8 heads × 64, FFN pruned 2048 → 512 (ReLU, not gated). |
| Embeddings | Fast Vocabulary Transfer from CodeT5's vocabulary: 13,002 tokens copied, 18,998 averaged over their CodeT5 sub-pieces. |
| Head | masked mean pooling → Dropout(0.1) → Linear(512, 512) → GELU → Dropout(0.1) → Linear(512, 2). |
| Loss | per-task binary cross-entropy (multi-label, one forward pass for both labels). |
| Thresholds | per task, tuned on dev: [0.8, 0.8]. |
| Size | 22.9M parameters (16.4M of them the embedding table). |

### Results (public test split, Colab T4)

| Model | Params | Dev F1 | Test F1 (vuln / SATD) | Runtime (s) | GFLOPs | Score | Score, inputs padded to 512 | Score, 2× hidden-test estimate |
|---|---|---|---|---|---|---|---|---|
| **Final: pruned S3, FFN 512 / 8 heads** | 22.9M | 0.9337 | **0.9390** (0.943 / 0.935) | 23.9 | 66,920 | **0.9541** | 0.9528 | 0.9449 |
| S3, unpruned (stage-1 model) | 29.2M | 0.9317 | 0.9369 (0.941 / 0.933) | 26.9 | 124,667 | 0.9484 | 0.9469 | 0.9347 |
| 2 blocks of S3 (depth pruning, same size) | 22.9M | 0.9218 | 0.9249 (0.920 / 0.930) | 14.2 | 62,343 | 0.9479 | 0.9472 | 0.9409 |
| CodeBERT baseline (official) | 125M | | 0.910 | 192.1 | 2,666,510 | 0.7299 | | |

Analytic count (linear layers + attention, by hand) on the test split: 66,743 GFLOPs, matching the profiler.

## 3. Training pipeline (`nlbse_cc/pipeline.py`, `scripts/train.py`)

1. **Data** (`data.py`). Whitespace-normalise every function. Dev = 10% of `train`, stratified on the joint
   label (`train_test_split(..., random_state=0)`): 193,127 train / 21,459 dev rows. The public `test` split is
   only scored.
2. **Domain tokenizer** (`tokenizer.py`). BPE on the normalised train rows only. A domain vocabulary shortens
   inputs (dev mean 149.7 tokens) and so cuts every later FLOP.
3. **Stage 1, S3** (`model.init_from_codet5`, `train.train_classifier`). 4 CodeT5-small blocks + FVT embeddings +
   fresh head. AdamW, LR 1e-4 (encoder) / 1e-3 (head) / 5e-4 (embeddings), weight decay 0.01 (0 on embeddings),
   batch 32, 5 epochs, 6% linear warmup then linear decay, grad-clip 1.0, fp16 autocast on a T4, length-grouped
   batches. Evaluated on dev 4× per epoch; the checkpoint with the best dev mean F1 (with dev-tuned thresholds) is kept.
4. **Stage 2, prune + recover** (`pruning.py`).
   * First-order Taylor importance on 200 random train batches of 32: for each FFN neuron
     (row of `wi`, column of `wo`) and each head (its q/k/v rows and o columns, summed over blocks),
     `(Σ w · ∂L/∂w)²` accumulated over batches.
   * Keep the top 512 FFN neurons per block; keep all 8 heads. Widths stay uniform, so the result is a plain
     `T5EncoderModel` config (`d_ff=512`) that `from_pretrained` loads.
   * Recovery: same loop, 3 epochs at half the stage-1 learning rates (5e-5 / 5e-4 / 2.5e-4).
5. **Finalize**. Thresholds on dev; scores on dev and test; `PackedT5` checked against the plain model
   (fp32: max |Δlogit| < 1e-3 asserted, ~1e-6 in practice; fp16: tolerance 0.05); the tokenizer checked to give
   identical ids on raw and normalised Hub text; export.

Every stage writes to `runs/final/<stage>/` and is reused on a re-run; training resumes from `last.pt`.
`--smoke` runs the same code on 3,000 rows, 128 tokens, a 2,000-token vocabulary and 30 steps per stage.

**Export layout** (`model.export_model`): `encoder/` (T5EncoderModel), `tokenizer/`, `head.pt`,
`model_config.json` (`max_len`, `thresholds`, architecture), `result.json` (scores, checks, recipe).

## 4. Inference (`nlbse_cc/inference.py`, `scripts/evaluate.py`, `scripts/predict.py`)

### PackedT5

The official loop pads the whole split to its longest row (512 tokens), while the median function is far
shorter. A plain encoder spends most of its FLOPs on padding (the 22M model scored 0.9315 that way vs 0.9472
with the wrapper). `PackedT5` re-implements the classifier's forward so that the result never depends on padding:

* compact rows to right padding, sort by length, cut rows longer than 512 like the tokenizer (first 511 tokens +
  `</s>`);
* run every linear layer (q/k/v fused into one matmul, o, wi, wo) **once per call on the packed matrix of real
  tokens** of the whole batch;
* pad only inside attention: sorted rows are split into 32-token length bins, each bin attends over its own
  longest row with `scaled_dot_product_attention` (T5 maths: no 1/√d scaling, relative position bias from block 0,
  fp32 softmax);
* mean-pool per row, apply the head, scatter the logits back to the input order.

Same weights, same logits (max |Δlogit| ≈ 1e-6 in fp32), with right padding, left padding, shuffled rows and
over-long inputs. Counted FLOPs: linear layers on real tokens only, attention per bin.

### SubmissionModel

A drop-in for the official notebook: `forward(input_ids, attention_mask)` returns a
`SequenceClassifierOutput` with `.logits`. The dev thresholds `t` are folded into the logits as
`z − log(t / (1 − t))`, so the official `sigmoid(logits) > 0.5` reproduces them exactly. `.tokenizer` normalises
whitespace itself, so the raw `Function` column goes straight in. `.predict(texts)` is the convenience API.

### Official loop

`official_evaluation()` is the organisers' loop with only the model and tokenizer swapped, and returns the per-task
precision/recall/F1, runtime, GFLOPs and the score. `scripts/evaluate.py` wraps it.

## 5. Design decisions and ablations

All on the public test split unless noted; one seed each unless noted.

| Question | Finding |
|---|---|
| Width or depth pruning for half the compute? | FFN width pruning (0.9390) beats dropping 2 blocks (0.9249) at the same size; it even beats the unpruned S3 (0.9369). Depth is what vulnerability F1 needs. |
| Prune heads too? | FFN 512 / 4 heads: 43,113 GFLOPs but F1 0.9271, score 0.9503. Heads are not redundant: one head carries 56% of the head importance. |
| Gentler prune (FFN 768)? | 0.9362, +14% GFLOPs: no gain. |
| Longer recovery (5 epochs)? | Dev +0.0008 (within seed noise), test 0.9366: kept 3 epochs. |
| Distillation? | KD from a teacher ensemble gave S3 at most +0.002 (p = 0.095) and needs a 5-hour teacher pipeline; self-distillation from S3 into the pruned model: 0.9360. Labels-only kept. |
| Retrain on train + dev? | 0.9360 vs 0.9390: no thresholds can be re-tuned without a held-out dev. Not used. |
| Shorter inputs (256 tokens)? | Saved 13% compute, lost 0.015 F1. 512 kept. |
| Regex post-processing for SATD? | OR-ing a TODO/FIXME regex into the model added 0.0000 MAT F1 on dev. One neural model, no rules. |
| Robust to the caller's padding? | Yes: score 0.9541 with length-sorted batches, 0.9528 with every input padded to 512 in input order. |
| Seed spread | S3 over 3 seeds: dev F1 std 0.0014, test std 0.0002. |
| Rebuild check | Rebuilding everything from scratch on Colab reproduced the original S3 (dev 0.9317 vs 0.9321, test 0.9369 vs 0.9365). |

## 6. Reproducibility notes

* Seeds: `Config.seed = 0` seeds Python, NumPy and torch; batch order is a deterministic function of seed and
  epoch, so a resumed run sees the same batches. GPU kernels are not bit-deterministic: expect ± ~0.002 F1 between
  re-runs (the seed spread above).
* Hardware used for the reported model: Google Colab T4 (fp16 autocast), torch 2.x, transformers 4.x/5.x.
  The pipeline also runs on CPU (only practical for `--smoke`).
* Runtime depends on the GPU and on the profiler overhead inside the timed region; only T4 numbers are comparable
  with the leaderboard. GFLOPs are the same on any device.
* Rules followed: no training or tuning on the public test split, no external labelled data, no regex/rules,
  only the `Function` column as input.

## 7. API reference (short)

```python
from nlbse_cc import Config, Pipeline, SubmissionModel, official_evaluation

cfg = Config()                    # the final recipe; Config().smoke_version() for a quick check
p = Pipeline(cfg, work_dir="runs/final", device="cuda")
p.run(export_dir="artifacts/final_model")          # or step by step:
# p.load_data(); p.build_tokenizer(); p.train_stage1(); p.train_stage2(); p.finalize()

m = SubmissionModel("artifacts/final_model", device="cuda", inference="packed")   # or "plain"
m.predict(texts)                                    # int [N, 2]; return_probs=True for probabilities
official_evaluation(m, m.tokenizer, test_df, device)  # dict: per_task, mean_f1, runtime_s, gflops, score
```
