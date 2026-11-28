# Artifacts

Outputs of the runs described in `results_cb.md`. Executed notebooks: `final/executed/`.
Code that produced them: `final/flib.py` and `final/make_notebooks.py` (`python final/make_notebooks.py`
regenerates `final/notebooks/`; `colab_all.ipynb` runs everything on a Colab/Kaggle T4).

- `tokenizer/` — the 32k byte-level BPE domain tokenizer every run uses (identical vocab/merges in all runs).
- `round1/<run>/` — one folder per round-1 run (Colab T4 training):
  - `result.json` — config, dev and public scores, train time; `best.json` — chosen checkpoint and thresholds
  - `train.log` — full training log; `pruned_units.json` — kept FFN neurons and heads (prune runs)
  - `model_config.json`, `encoder_config.json`, `head.pt` — everything of the export except the encoder weights
  - `dev_probs.npy`, `dev_labels.npy`, `val_probs.npy` — predicted probabilities (dev split, public split)
- `round1/_logs/`, `round1/f9.log` — runner logs and the f9 timing log.
- `round2/<run>/` — same files for the round-2 runs (Kaggle 2× T4): seeds 1 and 2 of f512_h8, the
  ls10 / ema / e6 / ls10_ema_e6 variants, and the two train-on-all runs (`*_full_s0`).
- `round2/_logs/`, `round2/f9.log`, `round2/f9_runs.csv`, `round2/f9_decision.json` — runner logs and the
  f9 timing and comparison of all 13 dev-selected runs; the numbers in `results_cb.md` come from these.
  Full run output: `final/executed/round2_kaggle_saved_run.log`.

The submitted model is f512_h8 seed 0: `round1/L4_prune_f512_h8_s0/`.

**Not in git:** the encoder weights (`export/encoder/model.safetensors`, ~90 MB per run, about 2 GB for both rounds)
exceed what this repo stores (no Git LFS; `.gitignore` excludes weights). They are in the Kaggle notebook
outputs and on Google Drive (`nlbse27_runs/`). To rebuild a model, put a run's `model.safetensors` in
`<run>/export/encoder/` next to these files and load it with `flib.load_run`.
