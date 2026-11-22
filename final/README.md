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

## Running on the server

1. Copy `final/notebooks/` and `final/run_parallel.sh` to a folder of your choice on the
   server. They only **read** `/scratch/user4/code_classification/kd_work/runs` (the S3 tokenizer,
   the S3 weights for the `_s3` runs, and the kd3 soft targets for the KD run). Every output goes
   to `final_runs/` next to the notebooks, and a guard refuses to write inside the old runs folder.
2. In each notebook's settings, check `GPU` (they alternate 0/1 by default; both GPUs are shared)
   and `HF_TOKEN` (or export `HF_TOKEN`). Optional: run one with `SMOKE = True` first (a few
   minutes, writes to `final_runs_smoke/`).
3. Start them all, inside `tmux`:

       bash run_parallel.sh            # JUPYTER=/path/to/venv/bin/jupyter if needed

   Or open each in Jupyter and choose Run All. Follow progress with
   `tail -f final_runs/<run>/train.log`. A run resumes from `last.pt` if it dies; a finished
   run is not retrained.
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
  model's own inference (`sorted600`). The configuration with the highest `score_dev` wins.

## Regenerating

`flib.py` is embedded in every notebook. After editing `flib.py` or `make_notebooks.py`:

    python final/make_notebooks.py
