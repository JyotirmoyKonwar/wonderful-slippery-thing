# NLBSE'27 Code Comment Classification — Experiment Results

All numbers are on the public `test` split (30,655 samples) of `NLBSE/nlbse27-code-comment-classification`, on a Tesla T4, unless noted otherwise.

Competition score:

```
score = 0.6 × mean F1 + 0.2 × max((1000 − runtime_s) / 1000, 0) + 0.2 × max((3,000,000 − GFLOPs) / 3,000,000, 0)
```

## Current best (Colab rebuild, 2026-11-25) — measured on a free Colab T4 with `f9_bench_compare`

Everything below was rebuilt from scratch on Colab (no server runs): domain tokenizer → S3 → students. Official-style timing
(profiler + 10 repetitions inside the timed region, batches of 600) with `PackedT5`; "sorted" = our length-sorted
batches, "max" = every input padded to 512 in input order (the organisers' notebook); "2×" = runtime and GFLOPs doubled
(hidden test is twice the public split). Thresholds tuned on the 10% dev split carved from `train`; validation = public split.
One seed each.

| Model | Params | Dev F1 | **Val F1** (vuln / SATD) | Runtime (s) | Profiler GFLOPs | **Score sorted** | Score max | Score 2× | vs 22M |
|---|---|---|---|---|---|---|---|---|---|
| **Pruned S3: FFN 512 / 8 heads** (`L4_prune_f512_h8_s0`) | 22.9M | **0.9337** | **0.9390** (0.943 / 0.935) | 23.9 | 66,920 | **0.9541** | **0.9528** | **0.9449** | **+0.0062** |
| Pruned S3: FFN 512 / 4 heads (`L4_prune_f512_h4_s0`) | 20.8M | 0.9198 | 0.9271 (0.926 / 0.929) | 15.5 | 43,113 | 0.9503 | 0.9490 | 0.9443 | +0.0024 (dev: tie) |
| S3, 4 blocks (`L4_pretrained_s0`) | 29.2M | 0.9317 | 0.9369 (0.941 / 0.933) | 26.9 | 124,667 | 0.9484 | 0.9469 | 0.9347 | +0.0005 |
| **22M model: 2 blocks of S3** (`L2_s3_s0`, reference) | 22.9M | 0.9218 | 0.9249 (0.920 / 0.930) | 14.2 | 62,343 | **0.9479** | 0.9472 | 0.9409 | — |
| 2 pretrained blocks (`L2_pretrained_s0`) | 22.9M | 0.9216 | 0.9233 (0.917 / 0.929) | 14.2 | 62,343 | 0.9470 | 0.9462 | 0.9400 | −0.0009 |
| *22M model without the padding-robust wrapper, every input padded to 512* | 22.9M | | 0.9249 | 51.3 | 197,590 | *0.9315* | | | |
| *CodeBERT baseline (official)* | 125M | | 0.910 | 192.1 | 2,666,510 | *0.7299* | | | |

* **Rebuild check:** the Colab S3 reproduces the server's S3 (dev 0.9317 vs 0.9321, val 0.9369 vs 0.9365); the domain
  tokenizer and embedding transfer are identical (13,002 copied / 18,998 averaged tokens, dev mean 149.7 tokens).
* **Width pruning beats depth pruning.** Cutting each FFN to 512 neurons (Taylor importance) and recovering 3 epochs at half
  LR keeps all 4 blocks at the 22M model's size and ~7% more compute, and is +0.0119 dev F1 over it (paired bootstrap
  p ≈ 0.000; f9's seed-noise rule accepts it: +0.0049 score_dev > 0.0011). It even beats the unpruned S3 it was cut from.
* **Padding robustness, measured:** without the wrapper the 22M model scores 0.9315 when the caller pads to 512; with it 0.9472.
* **Profiler share ≈ 1.00** on Colab's torch 2.14: the profiler counts attention too, so profiler and hand counts agree.
* **fp16 equivalence** of the wrappers vs the plain model: max |Δlogit| ≤ 0.016 for every model (tolerance 0.05).
### Improvement round (2026-11-26, T4, seed 0): recovery variants of the winner

| Run | Recovery | Dev F1 | Val F1 (vuln / SATD) | Analytic GFLOPs | Train (min) |
|---|---|---|---|---|---|
| `L4_prune_f512_h8_s0` (winner) | 3 epochs | 0.9337 | **0.9390** (0.943 / 0.935) | 66,743 | 22.5 |
| `L4_prune_f512_h8_e5_s0` | 5 epochs | **0.9345** | 0.9366 (0.941 / 0.932) | 66,743 | 37.4 |
| `L4_prune_f768_h8_s0` | 3 epochs, FFN 768 | 0.9335 | 0.9362 (0.940 / 0.932) | 76,368 | 23.2 |
| `L4_prune_f512_h8_skd_s0` | 3 epochs, self-KD from S3 | 0.9327 | 0.9360 (0.940 / 0.932) | 66,743 | 22.5 |

* None of the variants clears the seed-noise rule on dev (best: 5 epochs, +0.0008 dev F1 = +0.00049 score vs a
  threshold of 0.00065), and all are 0.0024–0.0030 lower on validation, so the winner's recipe is kept.
  Self-distillation from the in-sample S3 logits does not help (95% of the vulnerability targets are already
  near 0/1); a wider FFN costs +14% GFLOPs for no gain; longer recovery fits dev slightly better but not validation.
* **Full-data retrain** (`L4_prune_f512_h8_s0_full`: the winner's recipe on train + dev, 214,586 rows, last weights,
  the winner's dev thresholds [0.8, 0.8]; run on a Kaggle T4 because the Colab quota was exhausted): validation F1
  **0.9360** (0.942 / 0.930) vs 0.9390 for the held-out winner, same architecture (66,743 analytic GFLOPs). The extra
  11% data does not help; without a held-out dev the thresholds cannot be re-tuned, and the Taylor importance had to be
  recomputed on train + dev (the winner's own importance file predates the version that saves it), so the kept units
  differ slightly. Not used.
* The 6-block deeper-narrow extras were skipped to save GPU quota.

### Final model

**`L4_prune_f512_h8_s0`**: S3 (CodeT5-small, 4 blocks, domain tokenizer + FVT) width-pruned to FFN 512 / 8 heads by
Taylor importance, 3 recovery epochs, thresholds [0.8, 0.8] from dev. Validation F1 **0.9390** (vulnerability 0.943,
SATD 0.935), 23.9 s and 66,920 GFLOPs on a Colab T4 → **score 0.9541** (0.9528 with every input padded to 512,
0.9449 for the 2× hidden test), **+0.0062 over the 22M model** `L2_s3_s0` (0.9479). `final/notebooks/submission.ipynb`
(Drive: `submission_final.ipynb`) loads it (`FINAL_RUN`) and runs the organisers' evaluation loop.

## Earlier experiments: summary

| Model | Params | Vuln F1 | MAT F1 | **Mean F1** | Runtime (s) | GFLOPs | F1 term | Runtime term | FLOPs term | **Score** | Δ vs baseline | Score (max pad) | Score (hidden 2×) | Timing protocol |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S3 CodeT5-small KD (L4, len512, domtok)† | 29.2M | 0.944 | 0.933 | 0.939 | 25.8 | 0.12M | 0.563 | 0.195 | 0.192 | **0.950** | +0.220 | 0.917 | 0.937 | B |
| S3 CodeT5-small labels-only (L4, len512, domtok)† | 29.2M | 0.940 | 0.933 | 0.937 | 26.2 | 0.12M | 0.562 | 0.195 | 0.192 | 0.949 | +0.219 | 0.916 | 0.936 | B |
| S4 CodeT5-small labels-only (L4, len256, domtok)‡ | 29.2M | 0.918 | 0.930 | 0.924 | 20.8 | 0.10M | 0.554 | 0.196 | 0.193 | 0.943 | +0.213 | **0.934** | 0.932 | B |
| S4 CodeT5-small KD (L4, len256, domtok)‡ | 29.2M | 0.923 | 0.924 | 0.924 | 20.4 | 0.10M | 0.554 | 0.196 | 0.193 | 0.943 | +0.213 | 0.934 | 0.932 | B |
| CodeT5-small + domain tokenizer (32k), 6 layers | 35.5M | 0.946 | 0.932 | 0.939 | 44.2 | 0.17M | 0.563 | 0.191 | 0.188 | 0.943 | +0.213 | — | — | C |
| S1 linear + CWE features, KD† | — | 0.821 | 0.935 | 0.878 | 1.83 | 0.00017M | 0.527 | 0.200 | 0.200 | 0.926 | +0.196 | 0.926 | 0.926 | B (CPU)§ |
| S1 linear, KD† | — | 0.819 | 0.935 | 0.877 | 0.11 | 0.00017M | 0.526 | 0.200 | 0.200 | 0.926 | +0.196 | 0.926 | 0.926 | B (CPU)§ |
| S1 linear, labels-only† | — | 0.818 | 0.935 | 0.876 | 0.03 | 0.00017M | 0.526 | 0.200 | 0.200 | 0.926 | +0.196 | 0.926 | 0.926 | B (CPU)§ |
| S1 linear + CWE features, labels-only† | — | 0.821 | 0.932 | 0.876 | 0.12 | 0.00017M | 0.526 | 0.200 | 0.200 | 0.926 | +0.196 | 0.926 | 0.926 | B (CPU)§ |
| CodeT5-small | 36M | **0.952** | 0.907 | 0.930 | 72.4 | **0.28M** | 0.558 | 0.186 | **0.181** | 0.925 | +0.195 | — | — | C |
| S2 hybrid (wide + deep) L4, len512, KD† | 69.3M (encoder) | 0.934 | 0.932 | 0.933 | 36.9 | 0.44M | 0.560 | 0.193 | 0.171 | 0.923 | +0.193 | 0.886 | 0.887 | A§ |
| S2 hybrid (wide + deep) L4, len512, labels-only† | 69.3M (encoder) | 0.929 | 0.933 | 0.931 | 37.7 | 0.44M | 0.559 | 0.192 | 0.171 | 0.922 | +0.192 | 0.885 | 0.885 | A§ |
| Hybrid (wide + deep), CodeBERTa-small 6 layers, len512 (`hybrid_colab`) | — | 0.938 | 0.917 | 0.928 | 50.7 | 0.65M | 0.557 | 0.190 | 0.156 | 0.903 | +0.173 | 0.848 | 0.849 | A§ |
| UniXcoder-base | 126M | 0.950 | **0.919** | **0.935** | 127.3 | 1.18M | 0.561 | 0.175 | 0.121 | 0.857 | +0.127 | — | — | C |
| *CodeBERT baseline* | 125M | 0.939 | 0.881 | 0.910 | 192.1 | 2.67M | 0.546 | 0.162 | 0.022 | *0.730* | — | — | — | Official |
| CodeT5+ 770M (full FT) | 336M (encoder) | 0.931 | 0.902 | 0.916 | 398.4 | 3.57M | 0.550 | 0.120 | 0.000 | 0.670 | −0.060 | — | — | D |
| CodeT5+ 770M (LoRA) | 343M (encoder) | 0.913 | 0.910 | 0.911 | 418.4 | 3.57M | 0.547 | 0.116 | 0.000 | 0.663 | −0.067 | — | — | D |
| Qwen2.5-Coder-7B (QLoRA)\* | 7B | 0.692 | 0.796 | 0.744 | 906.5 | 11.57M | 0.446 | 0.019 | 0.000 | 0.465 | n/a | — | — | D |

Rows are sorted by score. All runtimes and scores are on the dynamic-padding path unless noted, on a Tesla T4. "Score (max pad)" is the score when every input is padded to 512, as in the official baseline. "—" means that value was not measured for that run. Params for the students are from the training logs (29.2M includes the 16.4M domain-tokenizer embedding; S2 is the encoder only, the wide branch adds 250k × 2 sparse weights). Seed 0 for every KD row.

**Timing protocols differ, so runtimes from different protocols are not strictly comparable:**

| | Batches | Repetitions | Profiler | Rows |
|---|---|---|---|---|
| Official | 600, input order, every input padded to 512 | 10, profiler + reps inside the timed region | yes | CodeBERT baseline |
| A | 600, length-sorted, padded per batch | 10, as official | yes | S2, `hybrid_colab` |
| B | 64, length-sorted, padded per batch | 10, as official | yes | S1, S3, S4 (`kd_bench_t4`) |
| C | 64, length-sorted, padded per batch | 1 pass (forward only under the profiler; the domain-tokenizer run also had a warm-up and CUDA syncs) | yes | CodeT5-small, domain tokenizer 6L, UniXcoder |
| D | — | wall time of the whole prediction loop | no (GFLOPs from a separate profiled pass, or analytic for Qwen) | CodeT5+, Qwen |

`final/notebooks/f9_bench_compare.ipynb` re-times every model it is given with one protocol (official-style, 10 reps, batches of 600, both length-sorted and padded-to-512-in-input-order). To bring the 6-layer domain-tokenizer model onto that protocol, add its export folder to f9's `EXTRA_EXPORTS`.

\* Qwen was scored on a random 6,000-sample subset of the test split, so it is not directly comparable.

† **The MAT regex rule is applied outside the model** (MAT prob = max(model, TODO/FIXME/XXX/HACK in a comment of the full text)) for every S1–S4 student and S2/hybrid. For S3 it changes nothing on dev (see `final/README.md`); the `final/` sweep drops it.

‡ **S4's test F1 depends on the regex.** With 256-token inputs 17.8% of dev functions are truncated, and the regex reads the full text, so it recovers MAT tags the model never saw. S4's best dev mean F1 *without* the regex was 0.891 (labels) / 0.891 (KD), against 0.932 for S3; with the regex its test mean F1 is 0.924. So S4 is not comparable with the regex-free `final/` runs. kd6 now writes both numbers (`no_regex` in `student_result.json`) for future runs.

§ **Compute the profiler does not count:** the TF-IDF featurisation, hand features and the regex run before the timed region (like tokenisation in the official notebook) and are reported separately (`preprocessing_s` / `tfidf_s`: 3.7–4.9 s for S2/hybrid). The profiler counts 0 FLOPs for sparse matmuls: S1 uses an analytic count (`2 × 2 × nnz`), and `hybrid/evaluate.py` now adds the same count for the wide branch (a few GFLOPs, negligible). See also [Measurement caveats](#measurement-caveats).

**Best measured so far: S3, CodeT5-small truncated to 4 layers with the domain tokenizer** (score 0.949 labels-only, 0.950 KD, dynamic padding). It beats the 6-layer domain-tokenizer model (0.943), which beats the original CodeT5-small (0.925) on F1 (+0.009) and efficiency (72.4 s → 44.2 s, −37% GFLOPs); note those two were timed with protocol C, S3 with B. KD is not used for the submission: kd7 accepted no KD student over its labels-only control (see below), so **S3 labels-only is the incumbent** that the `final/` sweep tries to beat. Its weak point is max padding (0.916): the `final/` wrappers (`PaddingRobust`, `PackedT5`) are built to remove that gap. UniXcoder has the highest F1 of the other models (0.935), but its score is 0.857.

**Knowledge-distillation (KD) students, re-timed on a T4:** the best run under dynamic padding is S3 KD (score 0.950, F1 0.939). Under max padding it drops to 0.917, and S4 KD is the most balanced student (0.943 dynamic, 0.934 max), but only with the regex (‡). See [Knowledge-distillation students](#knowledge-distillation-students-kd_bench_t4-re-timed-on-a-t4).

## Per-model details

### CodeBERT baseline — `CodeBERT_baseline.ipynb`
- Model: `NLBSE/nlbse27-code-comment-classification-baseline` (RoBERTa sequence classifier), fixed threshold 0.5.
- Inference: tokenizes the whole test set with `padding=True` (every input padded to 512), batch size 600, fp16 autocast, 10 profiled repetitions averaged.

| | Precision | Recall | F1 |
|---|---|---|---|
| Vulnerability | 0.943 | 0.935 | 0.939 |
| MAT | 0.978 | 0.802 | 0.881 |
| Average | 0.960 | 0.869 | 0.910 |

Runtime 192.1 s · 2,666,510 GFLOPs · **score 0.7299**

### CodeT5-small — `notebooks/CodeT5_small_finetune_kaggle.ipynb`
- `Salesforce/codet5-small` encoder + mean pooling + MLP head; full fine-tune.
- Train 193,127 / dev 21,459 (10% stratified) · MAX_LEN 512 · 5 epochs · BS 32 · LR 1e-4 (head 1e-3) · fp16.
- Training time 100.6 min; best dev mean F1 **0.9326** (Vuln 0.9519, MAT 0.9132) at the final step.
- Dev-tuned thresholds: [0.51, 0.25].

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Vulnerability | 0.969 | 0.960 | 0.945 | 0.952 |
| MAT | 0.997 | 0.986 | 0.840 | 0.907 |
| Average | 0.983 | 0.973 | 0.892 | 0.930 |

Runtime 72.4 s · 277,999.9 GFLOPs · **score 0.9248**

### CodeT5-small + domain tokenizer (32k) — `notebooks/codet5-small-domain-tokenizer-train_kaggle.ipynb`
- Same encoder, head and training recipe as CodeT5-small above, with a new byte-level BPE tokenizer (32k vocab, min frequency 2) trained on the train portion only. Whitespace is normalized before tokenizing.
- Embedding init is Fast Vocabulary Transfer: 13,002 tokens copied from the old vocab and 18,998 averaged from their old sub-pieces. Full fine-tune with `EMB_LR` 5e-4 for the embedding table (encoder LR 1e-4, head 1e-3) · 5 epochs · BS 32 · MAX_LEN 512 · fp16.
- Params 35.5M (embedding 16.4M). Train 193,127 / dev 21,459 (same split as the other CodeT5-small run).
- Tokenizer effect on dev: mean length 167.9 → 149.7 tokens (−10.8%), inputs over 512 tokens 2.0% → 0.3%.
- Training time and best dev step are not in the saved notebook outputs. Best dev mean F1 **0.9337** (reloaded export; the original CodeT5-small was 0.9326).
- Dev-tuned thresholds: [0.64, 0.94].

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Vulnerability | 0.965 | 0.953 | 0.940 | 0.946 |
| MAT | 0.998 | 0.993 | 0.877 | 0.932 |
| Average | 0.981 | 0.973 | 0.908 | 0.939 |

Test: 30,655 functions, mean 149.7 tokens, 0.33% truncated · Runtime 44.2 s · 173,883.2 GFLOPs · **score 0.9429**

### UniXcoder-base — `notebooks/UniXcoder_finetune_kaggle_res.ipynb`
- `microsoft/unixcoder-base` + mean pooling + MLP head; full fine-tune.
- Train 193,127 / dev 21,459 · MAX_LEN 512 · 4 epochs · BS 16 · LR 2e-5 (head 5e-4) · fp16.
- Training time 191.9 min; best dev mean F1 **0.9371** (Vuln 0.9533, MAT 0.9210).
- Dev-tuned thresholds: [0.37, 0.86].

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Vulnerability | 0.968 | 0.957 | 0.943 | 0.950 |
| MAT | 0.998 | 0.991 | 0.857 | 0.919 |
| Average | 0.983 | 0.974 | 0.900 | 0.935 |

Runtime 127.3 s · 1,181,014.5 GFLOPs · **score 0.8566**

### CodeT5+ 770M (full fine-tune) — `notebooks/codet5p-770m-ft.ipynb`
- `Salesforce/codet5p-770m` encoder (fp32 weights, fp16 autocast) + mean pooling + MLP head; all 336M parameters trained.
- Train 60,000 subsample (all MAT positives kept) / dev 6,000 · MAX_LEN 512 · 3 epochs (5,625 optimizer steps) · effective BS 32 · LR 2e-5 (head 1e-3) · MAT pos-weight 2.0 · grad checkpointing · early-stopping patience 4 (not triggered). Ran on Kaggle (T4).
- Training time 203.7 min (about 2.1 s/step); best dev mean F1 **0.9289** (Vuln 0.9389, MAT 0.9189) at step 5148/5625. Vulnerability dev F1 was still rising at the end of training.
- Dev-tuned thresholds: [0.47, 0.77].
- The dev → test drop (0.929 → 0.916) is larger than for the full-data runs (about 0.003). The 6k dev split has only about 99 MAT positives, so dev scores are optimistic.

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Vulnerability | 0.955 | 0.931 | 0.931 | 0.931 |
| MAT | 0.997 | 0.966 | 0.846 | 0.902 |
| Average | 0.976 | 0.949 | 0.888 | 0.916 |

Runtime 398.4 s (wall time of the prediction loop) · 3,574,974.2 GFLOPs (above the 3M cap, so the FLOPs term is 0) · **score 0.6702**

Even with a perfect F1 of 1.0, this model's score would be at most 0.6 + 0.120 = 0.720, which is below the baseline's 0.730. Under this measurement setup, an encoder of this size cannot beat the baseline.

### CodeT5+ 770M (LoRA) — `notebooks/CodeT5plus_770M_LoRA_finetune_colab_run.ipynb`
- `Salesforce/codet5p-770m` encoder (frozen fp32) + LoRA r=16 on q,k,v,o,wi,wo (8.13M trainable) + MLP head. LoRA was merged into the encoder for inference.
- Train 60,000 subsample (all MAT positives kept) / dev 6,000 · MAX_LEN 512 · 2 epochs · effective BS 32 · LR 3e-4 (head 1e-3) · MAT pos-weight 2.0 · fp16.
- Training time 151.8 min; best dev mean F1 **0.9188** (Vuln 0.9195, MAT 0.9180) at step 2500/3750.
- Dev-tuned thresholds: [0.52, 0.98]. The MAT threshold sits at the edge of the search grid.

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Vulnerability | 0.943 | 0.914 | 0.911 | 0.913 |
| MAT | 0.997 | 0.993 | 0.840 | 0.910 |
| Average | 0.970 | 0.954 | 0.875 | 0.911 |

Runtime 418.4 s (wall time of the prediction loop) · 3,574,974.2 GFLOPs (above the 3M cap, so the FLOPs term is 0) · **score 0.6631**

### Qwen2.5-Coder-7B (QLoRA) — `notebooks/Qwen25Coder_7B_QLoRA_finetune_results.ipynb`
- 4-bit NF4 base + LoRA r=16 on all attention/MLP projections (42.2M trainable) + MLP head on the last-token hidden state, using a prompt wrapper.
- Train 8,000 subsample (train label rate shifted to Vuln 0.47 / MAT 0.44) / dev 1,500 · MAX_LEN 256 (36.4% of inputs truncated) · 1 epoch · effective BS 32 · LR 1e-4.
- Training time 99.6 min; best dev mean F1 **0.7726** (Vuln 0.7159, MAT 0.8293).
- Dev-tuned thresholds: [0.34, 0.97].
- **Test = 6,000-sample random subset.**

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Vulnerability | 0.776 | 0.641 | 0.751 | 0.692 |
| MAT | 0.994 | 0.947 | 0.686 | 0.796 |
| Average | 0.885 | 0.794 | 0.718 | 0.744 |

Runtime 906.5 s (6k subset) · 11,567,300.5 GFLOPs (analytic estimate) · **score 0.4649**

## Knowledge-distillation students (kd_bench_t4, re-timed on a T4)

The soft targets came from kd3's stacked ensemble of UniXcoder + CodeT5-small + the lexical teacher. That ensemble passed the gate only narrowly: it beat UniXcoder alone by +0.0031 dev mean F1 against a +0.003 threshold, so the evidence that the three-teacher ensemble is better than UniXcoder alone is weak.

Every trained student from the KD runs was reloaded and re-timed on a Tesla T4 (Colab, 2 vCPU) with the same procedure: 30,655 test functions, 10 repetitions, fp16. Test F1 was recomputed with the dev-chosen thresholds, and it matches the training-GPU value to four decimals for every student the notebook compared. Each student is run in two variants: **kd** (trained with distillation from the teacher ensemble) and **labels** (the same student trained on hard labels only, the control). Everything is seed 0.

Naming: `L4` = encoder truncated to 4 layers, `len256`/`len512` = max input length, `domtok` = domain-trained tokenizer. Runtime is the T4 timing; the dynamic and max columns are the two padding modes (see [Measurement caveats](#measurement-caveats)). The hidden-test score assumes the hidden test is about twice the public size, so the runtime doubles.

The full results table, including these runs, is in the [Summary](#summary). Scores are on the public test split. The S1 CWE-kd runtime (1.83 s) is 15× its labels-only twin at the same model size, which points to a first-run or warm-up effect in the timing. It was not investigated.

### KD vs labels-only (same student, seed 0)

| Student | Δ test F1 (kd − labels) | Δ score dyn | Runtime dyn kd / labels (s) |
|---|---|---|---|
| S1 linear | +0.0006 | +0.0003 | 0.11 / 0.03 |
| S1 linear + CWE | +0.0013 | +0.0004 | 1.83 / 0.12 |
| S2 hybrid | +0.0017 | +0.0012 | 36.9 / 37.7 |
| S3 CodeT5-small, len512 | +0.0021 | +0.0014 | 25.8 / 26.2 |
| S4 CodeT5-small, len256 | −0.0003 | 0.0000 | 20.4 / 20.8 |

KD gives a small F1 gain in four of five students, and it is never larger than +0.0021. The S4 student is the only one where the gain is zero or negative.

### kd7 decision (KD helps over labels-only?)

The kd7 stage tests whether KD helps, using 2,000 bootstrap resamples and P_MAX = 0.05 as the threshold for the `kd_helps_p` value. Its columns are reported as they were written by the notebook. kd7 was run for the S1–S3 set and separately for S4, so each row is judged against its own run set.

| Student | Test F1 (kd) | kd_helps p | Dev gain | Beats 0.9248 on both paddings | Accepted |
|---|---|---|---|---|---|
| S1 linear | 0.8769 | 0.9625 | −0.0054 | yes | no |
| S1 linear + CWE | 0.8776 | 0.9835 | −0.0058 | yes | no |
| S2 hybrid | 0.9327 | 0.1990 | +0.0011 | no | no |
| S3 CodeT5-small, len512 | 0.9386 | 0.0945 | +0.0010 | no | no |
| S4 CodeT5-small, len256 | 0.9236 | 0.3180 | +0.0007 | yes | no |

None of the KD students is accepted. The smallest `kd_helps_p` is 0.095 (S3), above the 0.05 threshold, and none of the dev gains is large enough to change this.

### Training GPU vs T4

The students were trained on an NVIDIA RTX PRO 6000 Blackwell, and their runtime was re-measured on a T4. F1 is unchanged. Runtime on the T4 is about 2.0–2.4× the training-GPU value (dynamic padding):

| Student | Variant | Runtime dyn, training GPU (s) | Runtime dyn, T4 (s) |
|---|---|---|---|
| S2 hybrid | kd / labels | 18.5 / 18.3 | 36.9 / 37.7 |
| S3 CodeT5-small, len512 | kd / labels | 11.6 / 11.6 | 25.8 / 26.2 |
| S4 CodeT5-small, len256 | kd / labels | 8.6 / 9.0 | 20.4 / 20.8 |

The score on the T4 is the one recorded above, since the leaderboard runs on a T4.

## Final sweep: smaller students with the padding-robust wrapper (`final/`)

Seven new CodeT5-small students (domain tokenizer, labels-only unless noted), each trained once by an `f1_train_*` notebook on the RTX PRO 6000 Blackwell, 5 epochs (3 for the `_s3` runs), BS 32. Every run was scored through the `PaddingRobust` wrapper, which sorts rows by length, trims padding and bins inputs by 32 tokens, so its cost does not depend on how the caller pads. Its logits match the plain model to under 7e-6 (fp32) in all seven runs. Thresholds are tuned on dev (21,459 rows: 7,038 Vulnerability and 354 MAT positives); the public split (30,655 rows) was only scored. The decision uses dev only.

Naming: `L2`/`L3`/`L4` = encoder blocks kept (CodeT5-small has 6). `pretrained` = first N pretrained blocks with FVT embeddings; `s3` = first N blocks of the fine-tuned S3 student, trained again for 3 epochs at half the learning rate; `kd` = distillation from the kd3 soft targets.

| Run | Params | Dev Vuln | Dev MAT | **Dev F1** | Public Vuln | Public MAT | **Public F1** | Train (min) |
|---|---|---|---|---|---|---|---|---|
| L4 pretrained, seed 1 | 29.2M | 0.9458 | 0.9231 | **0.9345** | 0.9417 | 0.9310 | 0.9363 | 37 |
| L4 pretrained, seed 2 | 29.2M | 0.9444 | 0.9196 | 0.9320 | 0.9420 | 0.9307 | 0.9363 | 38 |
| L3 pretrained | 26.1M | 0.9357 | 0.9228 | 0.9293 | 0.9330 | 0.9279 | 0.9304 | 32 |
| L3 from S3 | 26.1M | 0.9365 | 0.9173 | 0.9269 | 0.9349 | 0.9300 | 0.9325 | 20 |
| L2 pretrained | 22.9M | 0.9167 | 0.9259 | 0.9213 | 0.9174 | 0.9213 | 0.9194 | 26 |
| L2 from S3 | 22.9M | 0.9225 | 0.9203 | 0.9214 | 0.9205 | 0.9325 | 0.9265 | 16 |
| L2 pretrained + KD | 22.9M | 0.9262 | 0.9198 | 0.9230 | 0.9242 | 0.9257 | 0.9249 | 34 |

The incumbent (S3 labels-only, L4, seed 0) is scored by `f9_bench_compare`, not listed here. Its two seed replicates have a dev mean F1 of 0.9332 (std 0.0017 over the two). The earlier KD seed-0 student scored dev 0.9325 / public 0.9381 through the wrapper.

### Paired bootstrap on dev (500 resamples, thresholds fixed)

| Comparison (a − b) | Δ dev F1 | 95% CI | P(a not better) |
|---|---|---|---|
| L3 pretrained − L4 seed 1 | −0.0052 | [−0.0078, −0.0025] | 1.00 |
| L3 pretrained − L4 seed 2 | −0.0027 | [−0.0062, +0.0008] | 0.94 |
| L2 pretrained − L4 seed 1 | −0.0132 | [−0.0165, −0.0097] | 1.00 |
| L2 pretrained − L4 seed 2 | −0.0107 | [−0.0141, −0.0067] | 1.00 |
| L3 from S3 − L3 pretrained | −0.0024 | [−0.0056, +0.0005] | 0.93 |
| L2 from S3 − L2 pretrained | +0.0002 | [−0.0041, +0.0043] | 0.47 |
| L2 KD − L2 pretrained | +0.0018 | [−0.0024, +0.0048] | 0.16 |
| L4 seed 1 − L4 seed 2 | +0.0025 | [−0.0005, +0.0060] | 0.07 |

### What the F1 results say

1. **Each block removed costs F1, and the cost grows.** Going from 4 to 3 blocks loses about 0.003–0.005 dev F1; going to 2 blocks loses about 0.011–0.013. The L2 loss is significant against both L4 seeds. The L3 loss is significant against seed 1 and not against seed 2, because the two L4 seeds themselves differ by 0.0025 (seed 1 − seed 2, p = 0.07). With two seeds, that is the size of noise to compare against.
2. **The loss is in Vulnerability, not MAT.** Dev Vulnerability F1 falls from about 0.945 (L4) to 0.936 (L3) and 0.917–0.926 (L2). Dev MAT F1 stays at 0.917–0.926 for every depth. MAT recall is 0.856–0.864 in all seven runs and precision is 0.98–1.00, the same ceiling noted in Observations. Only 354 dev MAT positives, so a single row moves MAT F1 by about 0.001.
3. **Starting from S3 does not help at 2 layers and may hurt at 3.** L2 from S3 equals L2 pretrained on dev (+0.0002, p = 0.47), and L3 from S3 is 0.0024 lower (p = 0.93). It trains in 16–20 minutes rather than 26–32. On the public split the `_s3` runs score higher than their pretrained twins (L3 +0.002, L2 +0.007), but that split was not used for the choice, and the gap there is mostly MAT, which has few positives.
4. **KD on the 2-layer student gives +0.0018 dev F1, not significant** (p = 0.16, CI includes 0). This matches the earlier S1–S4 result that KD is worth at most +0.002. It costs the 5-hour teacher pipeline, so it is not worth it.
5. **No small student matches L4 on dev.** The best 2- or 3-block run on dev is L3 pretrained (0.9293), 0.003–0.005 below L4.

### Expected score trade-off (estimate made before `f9`; superseded by the measured table at the top)

GFLOPs and runtime for the seven runs had not been measured when this was written (`f9_bench_compare` was still running). Taking each removed block as about 25% of S3's compute (115,929 GFLOPs, 25.8 s on a T4), the efficiency terms move by about +0.0032 per block removed at the public size and about twice that at the hidden 2× size, while 0.01 of mean F1 costs 0.006. Using the dev F1 above:

| Run | Δ dev F1 vs L4 mean (0.9332) | Δ score, public size | Δ score, hidden 2× |
|---|---|---|---|
| L3 pretrained | −0.0039 | ≈ +0.001 | ≈ +0.004 |
| L3 from S3 | −0.0063 | ≈ −0.001 | ≈ +0.003 |
| L2 pretrained | −0.0119 | ≈ −0.001 | ≈ +0.006 |
| L2 from S3 | −0.0118 | ≈ −0.001 | ≈ +0.006 |
| L2 pretrained + KD | −0.0102 | ≈ 0.000 | ≈ +0.007 |

These are rough: they assume exactly 25% per block and a runtime proportional to GFLOPs. All differences are below 0.01 and inside the seed-to-seed spread, so the public-size gain from shrinking is about zero. Shrinking pays only if the hidden test is about 2× the public one, and then only by about 0.003–0.007.

**Status: f9 has not been run yet; no measured GFLOPs/runtime for these seven runs exist in the repo.** When it has run, replace this table with `final/final_runs/f9_runs.csv` and `f9_decision.json`. f9 now:
* keeps the incumbent configuration unless a smaller one wins by more than the seed noise (0.6 × dev-F1 seed std in score units, see Caveats), so the 0.001–0.007 gains above would not switch the choice on their own;
* marks its decision **provisional** when it is not run on a T4, and then estimates T4 runtime as runtime measured on this GPU × 2.2 (the T4 / RTX PRO 6000 ratio above), not from GFLOPs: T4 runtime is dominated by per-op and profiler overhead, which a GFLOPs scaling ignores (and which flatters `PackedT5`, −64% ops). Re-run it on a T4 (`t4_bundle.zip`) for the final numbers.

### Caveats for this sweep

- One seed for every run except L4 (seeds 1 and 2; the incumbent seed 0 comes from f9). A choice among the smaller configurations is therefore not supported by seed variance yet. The f9 notebook warns about this when the chosen configuration has fewer than 3 seeds.
- Dev is used for checkpoint selection, threshold tuning, (in the KD pipeline) the stacker and the ensemble gate, and the configuration choice, so differences of a few thousandths on dev are optimistic. The two L4 seeds differ by 0.0025 dev F1 (std 0.0018); f9's noise rule uses that std until a configuration has its own seeds.
- The two `f2_prune_*_skd` / `_kd` runs differ only in the teacher: `_skd` distils from the unpruned S3 on rows S3 was trained on (in-sample logits, close to the labels: function matching), `_kd` from the kd3 out-of-fold ensemble (honest soft targets).
- Public F1 for the two L4 seeds (0.9363) is slightly below the 0.937–0.939 recorded for S3 above. That is within seed spread, but the cause was not checked.

## Observations

1. **The score depends mostly on efficiency.** CodeT5-small beats the baseline by +0.195. Only about 0.012 of that comes from F1; most comes from the FLOPs term (+0.16).
2. **MAT is where F1 improved.** MAT F1 went from 0.881 (baseline) to 0.907–0.919 because recall rose from 0.80 to 0.84–0.86. Vulnerability F1 improved by at most +0.013.
3. **Every model's MAT recall stops at about 0.84–0.88, with precision about 0.99.** The domain tokenizer run is the highest of these at 0.877 recall (MAT F1 0.932). Dev MAT F1 stays at exactly the same value across many evaluations, and the chosen MAT threshold swings between 0.05 and 0.94 without changing F1. So MAT probabilities are almost all near 0 or 1, and about 15% of MAT positives are missed by every model. These should be checked for label noise, duplicates, or truncation past 512 tokens.
4. **Large models are not competitive.** CodeT5+ 770M exceeds the FLOPs cap, so its score is capped at about 0.72 even with perfect F1. Full fine-tuning did better than LoRA (mean F1 0.916 vs 0.911, Vuln +0.018, MAT −0.008), but both were trained on 60k samples and both remain below CodeT5-small and UniXcoder, which were trained on the full 193k. Qwen 7B was trained with too little data and too short an input length to reach a useful F1.

## Measurement caveats

- **Padding:** the baseline pads every input to 512 tokens. Our notebooks use length-sorted batches with dynamic padding (mean about 200 tokens). This explains much of the FLOPs reduction; for example, UniXcoder is about the same size as CodeBERT but uses 2.3× fewer GFLOPs. If the official evaluation re-measures with fixed 512 padding, our efficiency terms will shrink.
- **Runtime:** the baseline and the Kaggle notebooks (CodeT5-small, UniXcoder) time only the forward pass under the profiler. The CodeT5+ notebooks (LoRA and full FT) and the Qwen notebook time the whole prediction loop without the profiler. The baseline averages 10 repetitions; our runs use a single pass.
- **Thresholds:** the baseline uses a fixed 0.5. Our runs use per-task thresholds tuned on a dev split carved from `train`; the test split was never used for tuning.
- **Compute the official profiler does not see** (report it in the paper): sparse matmuls count 0 FLOPs; `PackedT5` (and, depending on the transformers version, the HF T5 encoder itself) runs attention through `scaled_dot_product_attention`, which the profiler also counts as 0; featurisation and the regex run outside the timed region. `flib.analytic_gflops()` counts linear layers + attention by hand, and f1/f9 now report it next to the profiler number (`profiler_share`). The score uses the profiler number, as the organisers do.
- **Whitespace normalisation is now inside the tokenizer.** The domain tokenizer was trained on whitespace-collapsed text, but the official notebook tokenises the raw `Function` column. `flib.load_tok()` adds the normaliser to `tokenizer.json` (identical to `normalize_ws` on every Unicode code point, tested), so an exported tokenizer gives the same ids on raw and normalised text; f1 asserts this on 2,000 public rows. Re-run the finished f1 notebooks (they only reload and re-export) to refresh the exported tokenizers.
- **fp16:** the wrapper equivalence checks were fp32 only; f1/f9 now also compare plain vs wrapped model under fp16 autocast (the T4's precision) and warn above 0.05 max |Δlogit|.
- **CWE-style hand features** (S1 `_cwe`) still need organiser approval before any submission uses them.
- **Dev splits differ:** 21,459 samples (CodeT5-small, UniXcoder), 6,000 (both CodeT5+ runs), and 1,500 (Qwen). The smaller dev sets have few MAT positives, so their MAT F1 is noisy.
