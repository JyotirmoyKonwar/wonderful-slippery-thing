#!/usr/bin/env python
"""Score an exported model with the organisers' evaluation loop (CodeBERT_baseline.ipynb, unchanged apart
from the model and tokenizer): whole split tokenised with padding=True, batches of 600, torch profiler +
10 repetitions inside the timed region, sigmoid > 0.5. Prints GFLOPs, runtime, per-task F1 and the score.

    python scripts/evaluate.py --model-dir artifacts/final_model            # public test split
    python scripts/evaluate.py --model-dir artifacts/final_model --smoke    # first 1,200 rows

Runtime is only comparable to the leaderboard on a T4 (Colab / Kaggle).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from nlbse_cc import SubmissionModel, official_evaluation  # noqa: E402
from nlbse_cc.config import DATASET  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="artifacts/final_model")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default=None)
    ap.add_argument("--inference", default="packed", choices=["packed", "plain"],
                    help="packed = PackedT5 (the submitted, T4-timed path); plain = no wrapper")
    ap.add_argument("--repetitions", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None, help="optional JSON with the results")
    a = ap.parse_args()

    from datasets import load_dataset
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print("device:", device, torch.cuda.get_device_name(device) if device.type == "cuda" else "")
    model = SubmissionModel(a.model_dir, device, a.inference)
    print("thresholds", model.cfg["thresholds"], "| params",
          round(sum(p.numel() for p in model.parameters()) / 1e6, 1), "M")
    ds = load_dataset(DATASET, split=a.split)
    if a.smoke:
        ds = ds.select(range(1200))
    res = official_evaluation(model, model.tokenizer, ds.to_pandas(), device, repetitions=a.repetitions)
    if a.out:
        res.pop("predictions")
        with open(a.out, "w") as f:
            json.dump(dict(res, device=str(device), model_dir=a.model_dir, split=a.split, smoke=a.smoke), f, indent=2)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
