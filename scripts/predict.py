#!/usr/bin/env python
"""Predict [vulnerability, SATD] for C/C++ functions with an exported model.

    # a CSV / JSONL / Parquet file with a `Function` column
    python scripts/predict.py --model-dir artifacts/final_model --input funcs.csv --output preds.csv
    # a split of the competition dataset (adds the gold labels and prints F1)
    python scripts/predict.py --model-dir artifacts/final_model --hf-split test --output preds.csv
    # one function from the command line
    python scripts/predict.py --model-dir artifacts/final_model --text 'int f(char *s){ strcpy(buf, s); }'

Output columns: vulnerability, satd (0/1 after the dev-tuned thresholds), p_vulnerability, p_satd
(probabilities on the 0.5 scale: the thresholds are folded in, so p > 0.5 <=> predicted 1).
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from nlbse_cc import SubmissionModel  # noqa: E402
from nlbse_cc.config import DATASET  # noqa: E402


def read_input(a):
    if a.text:
        return pd.DataFrame({"Function": a.text})
    if a.hf_split:
        from datasets import load_dataset
        return load_dataset(DATASET, split=a.hf_split).to_pandas()
    ext = os.path.splitext(a.input)[1].lower()
    if ext == ".parquet":
        return pd.read_parquet(a.input)
    if ext in (".jsonl", ".json"):
        return pd.read_json(a.input, lines=ext == ".jsonl")
    return pd.read_csv(a.input)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="artifacts/final_model")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="csv / jsonl / parquet with a Function column")
    src.add_argument("--hf-split", help="train | test of " + DATASET)
    src.add_argument("--text", nargs="+", help="function source(s) given inline")
    ap.add_argument("--column", default="Function")
    ap.add_argument("--output", default=None, help="CSV to write (default: print)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=600)
    ap.add_argument("--inference", default="packed", choices=["packed", "plain"])
    a = ap.parse_args()

    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = SubmissionModel(a.model_dir, device, a.inference)
    df = read_input(a)
    t = time.time()
    P = model.predict(df[a.column].tolist(), a.batch_size, return_probs=True)
    print(f"{len(df)} functions in {time.time() - t:.1f}s on {device}", file=sys.stderr)
    out = pd.DataFrame({"vulnerability": (P[:, 0] > 0.5).astype(int), "satd": (P[:, 1] > 0.5).astype(int),
                        "p_vulnerability": P[:, 0].round(5), "p_satd": P[:, 1].round(5)})
    if "Label" in df:
        from sklearn.metrics import f1_score
        Y = np.array(df["Label"].tolist())
        f = [f1_score(Y[:, j], out.iloc[:, j]) for j in range(2)]
        print(f"F1 vulnerability {f[0]:.4f} | SATD {f[1]:.4f} | mean {np.mean(f):.4f}", file=sys.stderr)
    if a.output:
        out.to_csv(a.output, index=False)
        print("wrote", a.output, file=sys.stderr)
    else:
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
