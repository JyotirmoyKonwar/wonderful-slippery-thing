# Final model weights

This folder holds the exported final model `L4_prune_f512_h8_s0`. The weights are not committed to git
(about 90 MB). Put the export here so that it looks like this:

    artifacts/final_model/
      encoder/            config.json + model.safetensors   (T5EncoderModel, 4 blocks, d_ff 512, 8 heads)
      tokenizer/          tokenizer.json, tokenizer_config.json, special_tokens_map.json
      head.pt             classification head (state dict)
      model_config.json   {"max_len": 512, "thresholds": [0.8, 0.8], ...}

Where to get it:

* **The trained submission model**: the Colab run's export,
  `MyDrive/nlbse27/final_runs/L4_prune_f512_h8_s0/export/` (copy its contents here).
* **Retrain it**: `python scripts/train.py` writes the same layout to `runs/final/export/`
  (pass `--export-dir artifacts/final_model` to write it here directly).

Then: `python scripts/evaluate.py` (official loop + score) or `python scripts/predict.py --input ...`.
