# Teacher-ensemble distillation plan

> **Status (2026-11-24): carried out.** Results are in `RESULTS.md` (kd7: KD gave at most +0.002 F1 and
> no student was accepted; the ensemble passed the §3 gate by +0.0031 vs 0.003). The submission work
> continued labels-only in `final/`. This file is the original plan, kept for the paper.

Goal: get a student that costs **less than CodeT5-small** (72 s, 0.28M GFLOPs) at inference and keeps F1 at ≥ 0.930. The current best score is 0.925. The score rewards compute far more than F1 (0.01 F1 = 30 s = 90k GFLOPs, and the hidden test is 2× the public one). So the point of distillation is **not** to raise F1. It is to let a much smaller student keep the F1 that only bigger models reach today.

Only the student runs at submission. The teachers run during training only, so their size doesn't count against the score.

## 1. Teachers

| Teacher | Why it's in | Public test F1 (V / MAT / mean) | Role |
|---|---|---|---|
| **UniXcoder-base** (`microsoft/unixcoder-base`) | Best mean F1 and best MAT; RoBERTa family | 0.950 / 0.919 / **0.935** | Main teacher, both tasks |
| **CodeT5-small** (`Salesforce/codet5-small`) | Best vuln F1; different family, tokenizer and pretraining (T5 span denoising), so its errors are least correlated with UniXcoder's | **0.952** / 0.907 / 0.930 | Main teacher, both tasks (mainly vuln) |
| **Lexical/rule teacher**: MAT tag regex + TF-IDF wide linear (`distill/lexical.py`) | MAT regex alone gets P 1.000 / R 0.877 / **F1 0.935**, better than any neural MAT. TF-IDF+LR reaches 0.920 MAT | – / 0.935 / – | MAT only; gives the stacker an exact, near-free MAT signal |

**Left out:**
- **CodeT5+ 770M (full FT and LoRA):** trained on a 60k subsample, and its test F1 (0.916 / 0.911) is below both main teachers. It's the same family as CodeT5-small, so it adds little diversity, and 200 min per run makes cross-fitting (§2) too expensive. Bring the full-FT version back only if step 0 shows it adds ≥ +0.003 dev F1 to the ensemble.
- **Qwen2.5-Coder-7B QLoRA:** F1 0.744. It would hurt the ensemble.
- **Released CodeBERT baseline checkpoint:** it was trained on all of `train`, so its train-set predictions are in-sample (see §2), and it is weaker than both main teachers anyway.

## 2. Key requirement: out-of-fold teacher targets

The existing UniXcoder and CodeT5-small checkpoints were trained on almost all of `train`. On those same rows their probabilities are close to 0/1 and copy the labels, so distilling from them is just label training. The soft targets have to come from teachers that **did not see** the row:

- **2-fold cross-fitting** on the 193k train portion, using the same joint-label stratification as the earlier notebooks (`kdlib.load_data`), with exact-duplicate functions grouped into the same fold.
  - Teacher A trains on fold 1 and predicts fold 2; teacher B does the reverse. That gives one OOF logit per train row per teacher.
  - The dev split (21k) is never used to train a teacher. It is labelled by the average of the two fold models and used for the stacker, temperature and student checkpoint/threshold choice.
- Cost on a T4, with each half-data run about half the full-data time: UniXcoder 2 × ~100 min, CodeT5-small 2 × ~50 min. That's about 5 GPU-hours, or roughly 2 Kaggle sessions.
- Lexical teacher: the **same 2 folds** on CPU (minutes). Using the neural teachers' folds keeps every teacher's train logits in the same "trained on half the data" regime.
- **Save logits, not thresholded labels**, to `teachers/{name}_oof.npy` (train) and `teachers/{name}_dev.npy`.

## 3. Combining the teachers

1. Apply temperature scaling to each teacher's logits per task, fitted on dev NLL.
2. **Per-task logistic stacker** on dev, with inputs `[z_unix, z_t5s, z_lex, regex_flag]` → one ensemble logit per task. Fit it on half of dev and check it on the other half; fall back to a plain average of logits if the stacker doesn't beat it.
3. **Gate (step 0, do this first):** compare the ensemble's dev mean F1 with UniXcoder alone.
   - If the gain over UniXcoder + regex (a 2-feature stack) is < +0.003, the ensemble adds nothing. Distil from UniXcoder OOF + the regex and skip CodeT5-small cross-fitting.
   - This can be checked cheaply right away: re-run the existing two checkpoints on dev, which is held out for both, and average.

## 4. Students, cheapest first

| Student | Est. compute vs CodeT5-small | Notes |
|---|---|---|
| S1. **Wide linear + hand features** (`distill/lexical.py`) trained on ensemble soft targets | ≈ 0 GPU FLOPs, a few seconds | Ceiling is probably vuln ≈ 0.85, but even F1 0.90 at near-zero compute scores ≈ 0.94. Worth trying because it's cheap. ⚠ **Needs organiser approval:** `hand_features()` is our own code, not WeakSATD's, but many of its counts check for the same CWE patterns (dangerous calls, `sizeof` on a pointer, unchecked allocations, double free, `switch` without `default`, `%n`). Also run S1 without them (TF-IDF + MAT tag only) so there's a fallback if they are ruled out |
| S2. **Hybrid wide-and-deep** (`hybrid/`): CodeBERTa-small 6L + TF-IDF, with `--layers 4` | ~0.4–0.6× | The deep branch only needs to learn vuln; MAT comes from the wide branch + regex |
| S3. **CodeT5-small encoder truncated to 4 of 6 layers + domain tokenizer** (`notebooks/CodeT5_small_domain_tokenizer_train.ipynb`) | ~0.6× (−33% layers, −11% tokens); **measured 0.42×** (115,929 vs 277,999 GFLOPs) | Most likely to hold F1 ≈ 0.93. Initialise from the fine-tuned CodeT5-small teacher's bottom 4 layers |
| S4. Same as S3 with `max_len 256` | ~0.45× | Only if the S3 error analysis shows long inputs aren't driving errors |

For every student, the MAT output is post-processed as `max(student_MAT, regex_flag)` when the regex fires (precision 1.000).

## 5. Distillation loss

Each output is an independent Bernoulli, so there's no softmax across the two tasks:

```
L = Σ_task [ α · BCE(z_s, y)  +  (1 − α) · T² · BCE(σ(z_s / T), σ(z_teacher / T)) ]
```

- Start with T = 2, α = 0.3. Sweep α ∈ {0.1, 0.3, 0.5} on S3 only.
- MAT: about 15% of positives are missed by every model, and ~70% of those have no comment in `Function`. The teacher assigns them low probability, so the soft term already down-weights this label noise. Use a lower α for MAT (≈ 0.1) so the hard term doesn't push the student to memorise them.
- S3/S4 only: optionally add hidden-state matching to UniXcoder's mean-pooled embedding through a linear projection, with weight 0.1. Try this only if plain logit KD leaves more than 0.005 F1 on the table.

## 6. Experiments and decision rule

| # | Run | Question |
|---|---|---|
| 0 | Dev ensemble of the existing UniXcoder + CodeT5-small + regex | Is ensembling worth it at all? (§3 gate) |
| 1 | 2-fold cross-fit teachers → OOF logits | Produces the targets |
| 2 | Each student with **labels only** | Baseline for each student size |
| 3 | Same student **+ KD** | Does distillation help at that size? |
| 4 | Best 2 students × 3 seeds, official-style timing (`timed_predict`, 10 reps) and both dynamic and max-512 padding | Is the composite-score gain real and stable? |

Pick the student by **composite score on dev-equivalent timing**, not by F1. A student is accepted only if (a) KD beats labels-only for that student under a paired bootstrap on dev, and (b) its composite score beats CodeT5-small's 0.925 under both padding regimes. Score the public test once, at the end.

## 7. Open questions for the organisers
- Is training on teacher-generated soft targets (from permitted training data only) acceptable?
- Is a hand-written regex/feature branch allowed as part of "one model"? `hybrid/` assumes yes.
- Do not use the WeakSATD CWE rules directly until this is confirmed (see the data-audit notes).
- Are hand-written CWE-style features allowed when the vulnerability label is partly generated by the WeakSATD rules? This affects S1's `hand_features()` (see §4). None of the teachers use them.

## 8. Implementation

Generated by `python distill/make_notebooks.py` from `distill/kdlib.py` (and `distill/lexical.py`, `hybrid/*.py`). Each notebook embeds that code, so it runs on Kaggle without cloning the repo. To pass outputs along on Kaggle, attach the earlier notebook's output as input; files are found automatically.

| Notebook | HW | Plan step | Est. full run |
|---|---|---|---|
| `kd0_ensemble_gate` | T4 | §3 gate on existing checkpoints | ~5 min |
| `kd1_teacher_crossfit` | T4 | §2 OOF logits (4 jobs, resumable) | ~5.3 h (~3.5 h UniXcoder only) |
| `kd2_lexical_teacher` | CPU | §1 lexical teacher, same folds | 10–20 min |
| `kd3_stack_soft_targets` | CPU | §3 calibrate, stack, gate → `soft_targets.npz` | ~2 min |
| `kd4_student_s1_linear` | CPU | S1, labels vs KD (⚠ `USE_CWE_FEATURES`) | 20–40 min |
| `kd5_student_s2_hybrid` | T4 | S2, labels vs KD (`hybrid/train.py --soft_targets`) | ~2.5 h |
| `kd6_student_s3_codet5` | T4 | S3 (`MAX_LEN 512`) / S4 (`256`), labels vs KD | ~2.2 h / ~1.7 h |
| `kd7_compare_students` | CPU | §6 bootstrap + decision | < 2 min |

**Running everything at once (Colab).** `kd_all_colab` runs kd0 → kd7 in one notebook. Each stage runs as its own process from the generated `distill/stages/kd*.py` (the stage notebooks' code; `KD_SETTINGS` overrides their settings). Outputs go to Google Drive (`RUNS_ROOT`). After a disconnect, *Run all* again: finished stages, teacher folds and student variants are skipped, and training resumes from `last.pt` (except S2, which restarts the variant that was running). kd0's gate automatically decides whether CodeT5-small teachers are trained. The CPU stages (kd2, S1) run beside the GPU stages. `SMOKE = True` runs the whole chain on 3,000 rows into a separate folder. Estimate on an A100: ~3–4.5 h per seed.

**Own GPU server.** `kd_all_server` is the same pipeline for a Linux GPU machine:
* Outputs stay on local disk (`RUNS_ROOT`).
* Settings for `HF_TOKEN` (read token, exported to every stage) and `GPU` (`CUDA_VISIBLE_DEVICES`).
* An environment check, including that the torch build supports the GPU (Blackwell needs CUDA 12.8+).
* A last cell that zips the students into `students_for_bench.zip` for a Kaggle T4 benchmark.
* Estimated peak: ~8–12 GB VRAM, ~32 GB RAM with `PARALLEL_CPU`.

**Timing on one baseline.** Runtimes measured during `kd_all` are on the training GPU and are provisional. `kd_bench_t4` (Colab T4 runtime with the same Drive, or Kaggle T4) reloads every student, re-times it with both paddings, recomputes test F1 in fp16, and re-runs kd7 on those numbers (`kd7_compare_t4/decision.json`). Only T4 numbers are compared or reported.

Not implemented: the optional hidden-state matching in §5. It would need UniXcoder running during student training, so add it only if logit KD falls short.
