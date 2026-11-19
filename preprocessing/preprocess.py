"""Whitespace normalization for the NLBSE'27 code classification dataset.

Collapses every run of whitespace (spaces, tabs, newlines) in `Function` into a
single space and strips the ends. Nothing else changes: comments, identifiers,
casing, labels and the other columns are left as they are.

Why: clang-format indentation costs tokens. On a 20k train sample with the
CodeT5 tokenizer this cuts mean length from ~196 to ~168 tokens and the share of
functions longer than 512 tokens from 5.7% to 1.9%. That means less compute per
function and less truncation.

The same `normalize_whitespace` must be applied at inference time.

Usage:
    python preprocessing/preprocess.py [--out data/nlbse27_wsnorm]

Load the result with:
    from datasets import load_from_disk
    ds = load_from_disk("data/nlbse27_wsnorm")
"""

import argparse
import re

from datasets import load_dataset

DATASET = "NLBSE/nlbse27-code-comment-classification"
_WS = re.compile(r"\s+")


def normalize_whitespace(code: str) -> str:
    return _WS.sub(" ", code).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/nlbse27_wsnorm", help="output folder")
    args = ap.parse_args()

    ds = load_dataset(DATASET)
    ds = ds.map(
        lambda batch: {"Function": [normalize_whitespace(f) for f in batch["Function"]]},
        batched=True,
        desc="normalizing whitespace",
    )
    ds.save_to_disk(args.out)

    print(ds)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
