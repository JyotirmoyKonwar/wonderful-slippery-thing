# Final sweep: smaller, padding-robust S3 students

Goal: keep S3's F1 (labels-only CodeT5-small, 4 layers, domain tokenizer: public score 0.949 on a
T4; the KD twin scores 0.950) while cutting compute, and make the cost independent of how the
evaluator pads and batches.

## What changed compared with the kd runs

* **`PaddingRobust` wrapper** (`flib.py`). Same inputs and outputs as the model, but inside
  `forward` it sorts rows by length, trims padding and runs 32-token length bins. The model costs
  about the same whether it gets length-sorted batches or every input padded to 512. This fixes the
  0.950 → 0.917 drop seen with max padding. Its logits match the plain model to about 6e-6 (fp32)
  with right padding, left padding, shuffled rows, and inputs longer than 512 tokens, which it cuts
  the same way the tokenizer does.
* **Whitespace normalisation inside the tokenizer.** `load_tok()` adds a normaliser equal to
  `normalize_ws()` (tested on every Unicode code point) to the tokenizer, and the export saves it,
  so the model gives the same result whether the evaluator passes raw clang-formatted `Function`
  text (as the official notebook does) or pre-normalised text. f1 asserts this on 2,000 public rows.
* **No regex post-processing.** On dev, OR-ing the MAT tag regex into S3 added 0.0000 MAT F1, so
  one neural model predicts both labels.
* **Labels-only by default.** KD gave S3 at most +0.002 F1 (p = 0.095), and it needs the 5-hour
  teacher pipeline to reproduce. It is only tried again where it could matter, on the 2-layer
  student.

## The runs

| Notebook | Question |
|---|---|
| `f1_train_L4_pretrained_s1`, `_s2` | Seed spread of the incumbent (seed 0 exists) |
| `f1_train_L3_pretrained_s0` | 3 pretrained blocks: −25% compute. How much F1 is lost? |
| `f1_train_L2_pretrained_s0` | 2 pretrained blocks: −50% compute |
| `f1_train_L3_s3_s0`, `f1_train_L2_s3_s0` | Same depths, but starting from the fine-tuned S3 (3 epochs, half LR) |
| `f1_train_L2_pretrained_kd_s0` | Does KD (the existing kd3 soft targets) rescue the 2-layer student? |
| `f2_prune_*` | Structured width pruning of S3 (see below), incl. `_skd` (self-KD) and `_kd` (kd3 targets) |
| `f9_bench_compare` | After all of the above: re-score, time, compare, pick, bundle for a T4 |

Shorter inputs are not in the sweep. 384 tokens would save only 2.7% of compute (S4 at 256 saved
13% and lost 0.015 F1). Each block removed saves about 25% of S3's compute.

Exchange rate for judging a cut: halving compute at equal F1 is worth about +0.006 (public) /
+0.013 (hidden at 2×). Losing 0.01 mean F1 costs 0.006.

## f2: making L4 itself cheaper (packed forward + structured pruning)

Where L4's counted FLOPs go (torch profiler, 600 public rows): **100% are `aten::mm` in the linear
layers**; SDPA attention is not counted. Per block, q/k/v/o are 1/3 and the FFN 2/3. PaddingRobust
spent about 10% extra on padding inside its 32-token bins.

* **`PackedT5`** (`flib.py`): same weights and logits as the plain model (max |dlogit| 5e-6 in fp32,
  also with >512-token and left-padded input). Every linear layer runs once per call on the packed
  real tokens of the whole batch (q/k/v fused); only attention is padded, per length bin, via SDPA.
  On CPU: **−9.1% counted GFLOPs and −64% ops** per 600-row batch compared with PaddingRobust. Fewer
  ops matter on a T4 because the profiler sits inside the timed region. No retraining: f9 now
  scores and times every run with it (`packed:*` modes) and keeps `robust:sorted600` for comparison.
* **Structured width pruning** (`taylor_importance`, `prune_encoder`): first-order Taylor scores on
  train rows, then keep the top FFN neurons per block and the top heads (same heads in every
  block, since T5 shares the block-0 relative position bias). Widths stay uniform, so the export
  loads with `T5EncoderModel.from_pretrained`. Each `f2_prune_*` run starts from S3, prunes and
  fine-tunes for 3 epochs at half LR (the `_s3` recipe).
* **Distillation for the pruned model, two teachers.** `_skd` distils from the unpruned S3 itself.
  S3 was trained on those rows, so its logits are in-sample and close to the labels: this keeps the
  pruned model close to S3's function, it is not label smoothing (the notebook prints how many targets
  are near 0/1). `_kd` uses the kd3 out-of-fold ensemble targets instead (teachers never saw the row)
  as the honest control.

**Counted vs real FLOPs.** The profiler number (the official metric) misses the SDPA attention and
anything sparse. `analytic_gflops()` counts linear layers and attention by hand; f1 and f9 report
it next to the profiler number (`profiler_share` in f9). Put both in the paper.

Zero-shot check before any recovery training (CPU, 1,500 dev rows, so noisy):

| Pruned S3 | Counted GFLOPs | Dev vuln F1 | Dev MAT F1 |
|---|---|---|---|
| none | 100% | 0.938 | 0.894 |
| FFN 1024, 8 heads | 67% | 0.940 | 0.894 |
| FFN 512, 8 heads | 50% | 0.922 | 0.894 |
| FFN 1024, 4 heads | 50% | 0.773 | 0.875 |
| FFN 512, 4 heads | 33% | 0.758 | 0.870 |

FFN neurons are very redundant. Heads are not: one head holds 56% of the head importance.
The L2 student (also 50% of the compute) lost 0.012 dev F1, which is the bar to beat.

Run them like the f1 notebooks: `bash run_parallel.sh f2_prune_*.ipynb`. They read only the S3
student under `OLD_RUNS` (and the kd3 soft targets for `_kd`). Then re-run f9.

## Running on the server

1. Copy `final/notebooks/` and `final/run_parallel.sh` to a folder of your choice on the
   server. They only **read** `/scratch/user4/code_classification/kd_work/runs` (the S3 tokenizer,
   the S3 weights for the `_s3` runs, and the kd3 soft targets for the KD run). Every output goes
   to `final_runs/` next to the notebooks, and a guard refuses to write inside the old runs folder.
2. Every notebook uses **one GPU** (`GPU = "0"`; the shared server allows GPU 0 or GPU 1, never
   both). Pick the free one per launch with `FORCE_GPU`, and set `HF_TOKEN` (or export it).
   Optional: run one with `SMOKE = True` first (a few minutes, writes to `final_runs_smoke/`).
3. Start them inside `tmux` (the script queues jobs and must stay alive; needs bash ≥ 4.3):

       FORCE_GPU=0 MAX_JOBS=3 bash run_parallel.sh      # JUPYTER=/path/to/venv/bin/jupyter if needed

   `MAX_JOBS` runs share the GPU at once (default 3, `0` = all at once). Or open each in Jupyter
   and choose Run All. Follow progress with
   `tail -f final_runs/<run>/train.log`. A run resumes from `last.pt` if it dies; a finished
   run is not retrained (re-running it only reloads, re-checks and re-exports it, which also
   refreshes its exported tokenizer with the whitespace normaliser).
4. When all seven have finished, run `f9_bench_compare.ipynb` with the GPU as free as you can.
   It writes `final_runs/f9_runs.csv`, `f9_decision.json` and `t4_bundle.zip`.
5. If the chosen configuration has only one seed, set `SEED = 1` (then `2`) in its f1 notebook,
   run it, and re-run f9.
6. For leaderboard-grade runtime, upload `t4_bundle.zip` to Colab or Kaggle (T4), unzip it to
   `final_runs/`, set `OLD_RUNS = ""` in f9 and run it there. GFLOPs are exact anywhere. Off a T4,
   f9 estimates runtime from GFLOPs, scaled from S3's measured T4 numbers.

**Resources (estimates).** Per run: about 4–6 GB of GPU memory, 3–4 GB RAM and 1 CPU core. Alone
on a GPU, the 4-layer run took 31–40 min (5 epochs). With seven runs sharing two busy GPUs, expect
a few hours for the whole sweep.

## How the choice is made (f9)

* Thresholds and the choice use **dev only** (the same 10% split as every earlier run). The public
  validation split is scored once per model, for the paper.
* Per configuration: mean ± std of dev F1 over seeds, a paired bootstrap on dev against the
  incumbent (`L4_pretrained_s0`), and `score_dev = 0.6 × dev F1 + efficiency terms` with the
  model's own inference (`packed:sorted600`). The configuration with the highest `score_dev` wins,
  **unless its margin over the incumbent's configuration is within seed noise** (0.6 × the dev-F1
  seed std; 0.0018 while a configuration has fewer than 2 seeds): then the incumbent is kept.
* **Off a T4 the decision is provisional.** Runtime is then estimated as the runtime measured on
  this GPU × `T4_FACTOR` (2.2, from the RESULTS.md T4 re-timing), which keeps the per-op overhead
  that dominates T4 runtime; `RUNTIME_ESTIMATE = "gflops"` gives the old GFLOPs scaling.
* Every model is also checked against the plain model under fp16 autocast (what the T4 runs), not
  only fp32, and a warning is printed above 0.05 max |Δlogit|.
* `EXTRA_EXPORTS` re-times other exports (e.g. the 6-layer domain-tokenizer model, whose 0.943 was
  timed with a different protocol) with the same procedure.

## Regenerating

`flib.py` is embedded in every notebook. After editing `flib.py` or `make_notebooks.py`:

    python final/make_notebooks.py

## Running on Google Colab (free tier): `colab_runner.ipynb`

`python final/make_notebooks.py` also writes `notebooks/colab_runner.ipynb`, `notebooks/submission.ipynb` and
`final/colab_bundle_v3.zip` (every notebook the runner needs). Upload the runner and the bundle to
`MyDrive/nlbse27/` and open the runner on a **T4** runtime: Run all, allow Drive access once.

* One Colab session, Drive mounted once, every notebook run headless in dependency order (one at a time on a T4).
  Outputs, logs and executed notebooks go to `MyDrive/nlbse27/final_runs/`. **Disconnected? Run all again:** finished
  runs are skipped, running ones resume from `last.pt`, f9 from its cache.
* Without the server's runs everything is rebuilt: `L4_pretrained_s0` trains the domain tokenizer
  (`final_runs/_tokenizer`) and is S3; `_s3` / prune runs start from it (`S3_FROM`).
* `PLAN` picks the queue: `"free"` (the first round: S3, the 22M model, two prunes, f9), `"improve"` (below), `"full"`.

### `PLAN = "improve"` (the improvement round)

| Order | Notebook | What |
|---|---|---|
| 1–3 | `f2_prune_L4_prune_f512_h8_e5_s0`, `_skd_s0`, `L4_prune_f768_h8_s0` | better recovery of the winner: 5 epochs; self-distillation from S3; gentler FFN 768 prune |
| 4 | `f3_full_best` | **final model**: the best of the winner and 1–3 (dev F1 + compute estimate, `FULL_CANDIDATES`) retrained on train + dev (`FULL = True`): same pruned units (twin's `importance.pt`), last weights, twin's dev thresholds; its dev scores are in-sample |
| 5 | `f9_bench_compare` | times the reference (22M), the old winner, the chosen recipe and its full retrain with **`FastT5`** (PackedT5 with 45% fewer kernels per forward: fused RMSNorm, attention bias cast once per call, 64-token bins; identical logits) and once with `PackedT5` for comparison; prints the **submission model** and writes `f9_error_analysis.json` (vulnerability errors by project group and length, SATD misses by comment visibility) |
| 6–7 | `f1_train_L6_pretrained_s0` → `f2_prune_L6_prune_f512_h8_s0` | deeper-but-narrow: all 6 blocks, each pruned to FFN 512 / 8 heads |
| 8 | `f9_bench_compare@2` | times the 6-block model (the rest comes from the cache) |

Full-data runs never take part in f9's dev-based choice (dev was in their training data); f9 reports the full retrain
of the chosen configuration as the submission model.

### `submission.ipynb`

The final model inside the **organisers' unmodified evaluation loop** (`CodeBERT_baseline.ipynb`: whole test set
tokenised with `padding=True`, batches of 600, profiler + 10 repetitions, `sigmoid > 0.5`). `SubmissionModel`
returns `.logits` like a Hugging Face classifier; the tokenizer normalises whitespace itself, `PackedT5` keeps the cost
independent of the padding, and the dev-tuned thresholds are folded into the logits (`z − log(t / (1 − t))`), so the
official 0.5 cut reproduces them exactly. `FINAL_RUN = "L4_prune_f512_h8_s0"` (the final model) is loaded from
`RUNS_ROOT/FINAL_RUN/export`; `INFERENCE = "packed"` is the path timed on the T4 (score 0.9541). `"fast"` (`FastT5`)
gives the same logits with fewer kernels but was not timed on a T4 (the Colab quota ran out).

**Outcome of the improvement round (2026-11-26):** the recovery variants (1–3) and the full-data retrain (4, run on
Kaggle) all scored below the winner on validation (0.9360–0.9366 vs 0.9390), so the final model is the held-out
`L4_prune_f512_h8_s0`; steps 5–8 were not run. See `RESULTS.md`.
