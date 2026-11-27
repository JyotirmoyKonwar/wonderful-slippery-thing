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

**Not in git:** the encoder weights (`export/encoder/model.safetensors`, ~90 MB per run, 650 MB for round 1)
exceed what this repo stores (no Git LFS; `.gitignore` excludes weights). They are in the Kaggle notebook
outputs and on Google Drive (`nlbse27_runs/`). To rebuild a model, put a run's `model.safetensors` in
`<run>/export/encoder/` next to these files and load it with `flib.load_run`.
