"""Seeding, device selection, logging and JSON helpers."""

import json
import os
import platform
import random
import sys

import numpy as np
import torch


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def setup(seed=0, device=None):
    """Seeds everything and returns (device, amp_dtype): bf16 on Ampere+, fp16 on a T4, no autocast on CPU."""
    set_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = None
    if device.type == "cuda":
        amp = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        print(torch.cuda.get_device_name(device),
              f"{torch.cuda.get_device_properties(device).total_memory / 2**30:.1f} GiB")
    print("device", device, "| amp", amp, "| torch", torch.__version__)
    return device, amp


class Tee:
    """Copies stdout to a log file too (`sys.stdout = Tee(path)`), so `tail -f` works on headless runs."""

    def __init__(self, path):
        self.f = open(path, "a", buffering=1)
        self.out = sys.stdout.out if isinstance(sys.stdout, Tee) else sys.stdout

    def write(self, s):
        self.out.write(s); self.f.write(s)

    def flush(self):
        self.out.flush(); self.f.flush()

    def __getattr__(self, k):
        return getattr(self.out, k)


def save_json(obj, path):
    """Atomic JSON write that understands numpy / torch values."""
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, (np.ndarray, torch.Tensor)):
            return o.tolist()
        raise TypeError(type(o))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=conv)
    os.replace(tmp, path)


def hardware():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"gpu": gpu, "cpu": platform.processor() or platform.machine(), "n_cpu": os.cpu_count(),
            "torch": torch.__version__}
