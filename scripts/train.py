#!/usr/bin/env python
"""End-to-end training of the final model (tokenizer -> S3 -> prune -> recover -> export).

    python scripts/train.py                              # full run, roughly 1-1.5 h on a T4
    python scripts/train.py --smoke                      # few-minute pipeline check on a subsample
    python scripts/train.py --stage tokenizer            # stop after a stage (data|tokenizer|stage1|stage2|all)

Outputs go to --work-dir (default runs/final); the exported model to --export-dir (default <work-dir>/export).
Re-running continues where it stopped: finished stages are reused, training resumes from last.pt.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nlbse_cc import Config, Pipeline  # noqa: E402
from nlbse_cc.utils import Tee  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", default="runs/final")
    ap.add_argument("--export-dir", default=None, help="default: <work-dir>/export")
    ap.add_argument("--data-dir", default="", help="optional datasets.load_from_disk folder (offline)")
    ap.add_argument("--device", default=None, help="cuda | cuda:1 | cpu (default: cuda if available)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", default="all", choices=["data", "tokenizer", "stage1", "stage2", "all"])
    ap.add_argument("--smoke", action="store_true", help="tiny subsample + 30 steps per stage")
    a = ap.parse_args()

    cfg = Config(seed=a.seed)
    if a.smoke:
        cfg = cfg.smoke_version()
    p = Pipeline(cfg, a.work_dir, a.data_dir, a.device)
    sys.stdout = Tee(p.path("train.log"))
    print("recipe:", cfg.to_dict())
    p.load_data()
    if a.stage == "data":
        return
    p.build_tokenizer()
    if a.stage == "tokenizer":
        return
    p.train_stage1()
    if a.stage == "stage1":
        return
    p.train_stage2()
    if a.stage == "stage2":
        return
    p.finalize(a.export_dir)


if __name__ == "__main__":
    main()
