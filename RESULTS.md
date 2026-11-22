# NLBSE'27 Code Comment Classification — Experiment Results

All numbers are on the public `test` split (30,655 samples) of `NLBSE/nlbse27-code-comment-classification`, on a Tesla T4, unless noted otherwise.

Competition score:

```
score = 0.6 × mean F1 + 0.2 × max((1000 − runtime_s) / 1000, 0) + 0.2 × max((3,000,000 − GFLOPs) / 3,000,000, 0)
```

## Summary

| Model | Params | Vuln F1 | MAT F1 | **Mean F1** | Runtime (s) | GFLOPs | F1 term | Runtime term | FLOPs term | **Score** | Δ vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **CodeT5-small + domain tokenizer (32k)** | 35.5M | 0.946 | 0.932 | 0.939 | 44.2 | 0.17M | 0.563 | 0.191 | 0.188 | **0.943** | **+0.213** |
| CodeT5-small | 36M | **0.952** | 0.907 | 0.930 | 72.4 | **0.28M** | 0.558 | 0.186 | **0.181** | 0.925 | +0.195 |
| UniXcoder-base | 126M | 0.950 | **0.919** | **0.935** | 127.3 | 1.18M | 0.561 | 0.175 | 0.121 | 0.857 | +0.127 |
| *CodeBERT baseline* | 125M | 0.939 | 0.881 | 0.910 | 192.1 | 2.67M | 0.546 | 0.162 | 0.022 | *0.730* | — |
| CodeT5+ 770M (full FT) | 336M (encoder) | 0.931 | 0.902 | 0.916 | 398.4 | 3.57M | 0.550 | 0.120 | 0.000 | 0.670 | −0.060 |
| CodeT5+ 770M (LoRA) | 343M (encoder) | 0.913 | 0.910 | 0.911 | 418.4 | 3.57M | 0.547 | 0.116 | 0.000 | 0.663 | −0.067 |
| Qwen2.5-Coder-7B (QLoRA)\* | 7B | 0.692 | 0.796 | 0.744 | 906.5 | 11.57M | 0.446 | 0.019 | 0.000 | 0.465 | n/a |

\* Qwen was scored on a random 6,000-sample subset of the test split, so it is not directly comparable.

**Current best submission candidate: CodeT5-small with a domain-trained tokenizer (score 0.943).** It beats the original CodeT5-small (0.925) on both F1 (+0.009) and efficiency: runtime drops from 72.4 s to 44.2 s and GFLOPs drop by 37%. It also has the highest F1 of the CodeT5-small runs. UniXcoder has the highest F1 of the other models (0.935), but its score is 0.857.

**Knowledge-distillation (KD) students, re-timed on a T4:** the best run under dynamic padding is S3 KD (score 0.950, F1 0.939), which is above the candidate's 0.943. Under max padding it drops to 0.917, and S4 KD is the most balanced student (0.943 dynamic, 0.934 max). The kd7 comparison accepted no KD student over its labels-only control, so the candidate above is not replaced. See [Knowledge-distillation students](#knowledge-distillation-students-kd_bench_t4-re-timed-on-a-t4).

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

Every trained student from the KD runs was reloaded and re-timed on a Tesla T4 (Colab, 2 vCPU) with the same procedure: 30,655 test functions, 10 repetitions, fp16. Test F1 was recomputed with the dev-chosen thresholds, and it matches the training-GPU value to four decimals for every student the notebook compared. Each student is run in two variants: **kd** (trained with distillation from the teacher ensemble) and **labels** (the same student trained on hard labels only, the control). Everything is seed 0.

Naming: `L4` = encoder truncated to 4 layers, `len256`/`len512` = max input length, `domtok` = domain-trained tokenizer. Runtime is the T4 timing; the dynamic and max columns are the two padding modes (see [Measurement caveats](#measurement-caveats)). The hidden-test score assumes the hidden test is about twice the public size, so the runtime doubles.

| Student | Variant | Test F1 | Vuln F1 | MAT F1 | Runtime dyn (s) | Runtime max (s) | GFLOPs (dyn) | **Score (dyn)** | Score (max) | Score (hidden) |
|---|---|---|---|---|---|---|---|---|---|---|
| S3 CodeT5-small, L4, len512, domtok | kd | 0.9386 | 0.9444 | 0.9328 | 25.8 | 100.4 | 115,929 | **0.9503** | 0.9167 | 0.9374 |
| S3 CodeT5-small, L4, len512, domtok | labels | 0.9365 | 0.9403 | 0.9326 | 26.2 | 100.3 | 115,929 | 0.9489 | 0.9155 | 0.9360 |
| S4 CodeT5-small, L4, len256, domtok | labels | 0.9239 | 0.9179 | 0.9298 | 20.8 | 36.9 | 101,984 | 0.9433 | **0.9338** | 0.9324 |
| S4 CodeT5-small, L4, len256, domtok | kd | 0.9236 | 0.9233 | 0.9240 | 20.4 | 36.7 | 101,984 | 0.9433 | 0.9337 | 0.9324 |
| S1 linear + CWE features | kd | 0.8776 | 0.8206 | 0.9346 | 1.83 | 1.83 | 170.8 | 0.9262 | 0.9262 | 0.9258 |
| S1 linear | kd | 0.8769 | 0.8193 | 0.9346 | 0.11 | 0.11 | 170.7 | 0.9261 | 0.9261 | 0.9261 |
| S1 linear | labels | 0.8763 | 0.8175 | 0.9351 | 0.03 | 0.03 | 170.7 | 0.9258 | 0.9258 | 0.9258 |
| S1 linear + CWE features | labels | 0.8763 | 0.8207 | 0.9319 | 0.12 | 0.12 | 170.8 | 0.9258 | 0.9258 | 0.9257 |
| S2 hybrid (wide + deep), L4, len512 | kd | 0.9327 | 0.9336 | 0.9318 | 36.9 | 74.2 | 435,494 | 0.9232 | 0.8855 | 0.8868 |
| S2 hybrid (wide + deep), L4, len512 | labels | 0.9310 | 0.9291 | 0.9328 | 37.7 | 74.2 | 435,494 | 0.9220 | 0.8845 | 0.8854 |

Scores are on the public test split. The S1 CWE-kd runtime (1.83 s) is 15× its labels-only twin at the same model size, which points to a first-run or warm-up effect in the timing. It was not investigated.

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

## Observations

1. **The score depends mostly on efficiency.** CodeT5-small beats the baseline by +0.195. Only about 0.012 of that comes from F1; most comes from the FLOPs term (+0.16).
2. **MAT is where F1 improved.** MAT F1 went from 0.881 (baseline) to 0.907–0.919 because recall rose from 0.80 to 0.84–0.86. Vulnerability F1 improved by at most +0.013.
3. **Every model's MAT recall stops at about 0.84–0.88, with precision about 0.99.** The domain tokenizer run is the highest of these at 0.877 recall (MAT F1 0.932). Dev MAT F1 stays at exactly the same value across many evaluations, and the chosen MAT threshold swings between 0.05 and 0.94 without changing F1. So MAT probabilities are almost all near 0 or 1, and about 15% of MAT positives are missed by every model. These should be checked for label noise, duplicates, or truncation past 512 tokens.
4. **Large models are not competitive.** CodeT5+ 770M exceeds the FLOPs cap, so its score is capped at about 0.72 even with perfect F1. Full fine-tuning did better than LoRA (mean F1 0.916 vs 0.911, Vuln +0.018, MAT −0.008), but both were trained on 60k samples and both remain below CodeT5-small and UniXcoder, which were trained on the full 193k. Qwen 7B was trained with too little data and too short an input length to reach a useful F1.

## Measurement caveats

- **Padding:** the baseline pads every input to 512 tokens. Our notebooks use length-sorted batches with dynamic padding (mean about 200 tokens). This explains much of the FLOPs reduction; for example, UniXcoder is about the same size as CodeBERT but uses 2.3× fewer GFLOPs. If the official evaluation re-measures with fixed 512 padding, our efficiency terms will shrink.
- **Runtime:** the baseline and the Kaggle notebooks (CodeT5-small, UniXcoder) time only the forward pass under the profiler. The CodeT5+ notebooks (LoRA and full FT) and the Qwen notebook time the whole prediction loop without the profiler. The baseline averages 10 repetitions; our runs use a single pass.
- **Thresholds:** the baseline uses a fixed 0.5. Our runs use per-task thresholds tuned on a dev split carved from `train`; the test split was never used for tuning.
- **Dev splits differ:** 21,459 samples (CodeT5-small, UniXcoder), 6,000 (both CodeT5+ runs), and 1,500 (Qwen). The smaller dev sets have few MAT positives, so their MAT F1 is noisy.
