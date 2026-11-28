# Final sweep: smaller, padding-robust S3 students

Goal: keep S3's F1 (labels-only CodeT5-small, 4 layers, domain tokenizer: public score 0.950)
while cutting compute, and make the cost independent of how the evaluator pads and batches.

## What changed compared with the kd runs

* **`PaddingRobust` wrapper** (`flib.py`). Same inputs and outputs as the model, but inside
  `forward` it sorts rows by length, trims padding and runs 32-token length bins. The model costs
  about the same whether it gets length-sorted batches or every input padded to 512. This fixes the
  0.950 → 0.917 drop seen with max padding. Its logits match the plain model to about 6e-6 (fp32)
  with right padding, left padding, shuffled rows, and inputs longer than 512 tokens, which it cuts
  the same way the tokenizer does.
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

Run them like the f1 notebooks (see *Running on Colab*). They read only the S3 student under
`OLD_RUNS`. Then re-run f9.

## Running on Colab

1. **Drive layout.** Every notebook mounts Drive. It reads from `OLD_RUNS` and writes to `RUNS_ROOT`:

       MyDrive/nlbse27_runs/kd_work_runs/    <- copy from the server's kd_work/runs (READ ONLY):
           kd_student_S3_codet5s_L4_len512_domtok_labels_seed0/   (tokenizer/, encoder/, head.pt, student_result.json)
           kd_student_S3_codet5s_L4_len512_domtok_kd_seed0/       (only for f9's legacy comparison)
           kd3_soft_targets/soft_targets.npz                      (only for L2_pretrained_kd)
       MyDrive/nlbse27_runs/final/           <- outputs, one folder per run

   The f1 runs already trained on the server are reused by f9 if you copy each
   `final_runs/<run>/export/` to `MyDrive/nlbse27_runs/final/<run>/export/`.
2. Use a **T4 runtime**. A notebook stops with an error if it finds no GPU, rather than training on the
   CPU. Add `HF_TOKEN` in the settings cell or Colab secrets. You can run one notebook with
   `SMOKE = True` first as a few-minute check.
3. Open each `f2_prune_*` notebook (and any `f1_train_*` not done yet) and choose *Run all*. Run them
   one after another, or in separate runtimes at the same time. After a disconnect, *Run all* again:
   training resumes from `last.pt` on Drive, and finished runs are skipped. Progress is in
   `RUNS_ROOT/<run>/train.log`.
4. Run `f9_bench_compare` last, alone on a T4. On a T4 the runtime is measured, so no bundle is
   needed. On another GPU (L4/A100) it is estimated from GFLOPs. Set `MAKE_BUNDLE = True` there and
   re-time the bundle on a T4.
5. If the chosen configuration has only one seed, set `SEED = 1` (then `2`) in its notebook, run
   it, and re-run f9.

**Time on a T4 (estimate).** Training is roughly 2–3× slower than on the RTX PRO 6000: about
60–90 min per 4-block 5-epoch run, and 35–50 min per 3-epoch `f2_prune` run. All six prune runs are
about 4–5 h, which takes more than one free-tier session; resuming takes care of that.
`run_parallel.sh` is only for a multi-GPU server.

## How the choice is made (f9)

* Thresholds and the choice use **dev only** (the same 10% split as every earlier run). The public
  validation split is scored once per model, for the paper.
* Per configuration: mean ± std of dev F1 over seeds, a paired bootstrap on dev against the
  incumbent (`L4_pretrained_s0`), and `score_dev = 0.6 × dev F1 + efficiency terms` with the
  model's own inference (`sorted600`). The configuration with the highest `score_dev` wins.

## Regenerating

`flib.py` is embedded in every notebook. After editing `flib.py` or `make_notebooks.py`:

    python final/make_notebooks.py
