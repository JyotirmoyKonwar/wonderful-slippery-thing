"""Build hybrid_colab.ipynb: a self-contained Colab notebook that embeds the current
hybrid/model.py, train.py and evaluate.py via %%writefile. Re-run after editing them:

    python hybrid/make_colab.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "hybrid_colab.ipynb")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def embed(name):
    with open(os.path.join(HERE, name)) as f:
        return code(f"%%writefile hybrid/{name}\n" + f.read())


cells = [
    md("""
# NLBSE'27 — Hybrid wide-and-deep model (Colab)

One model and one forward pass produce **two predictions**, `[vulnerability, MAT]`:

* **Encoder branch:** CodeBERTa-small (6 layers) followed by an MLP. It carries most of the vulnerability signal.
* **TF-IDF branch:** a sparse linear layer over code tokens and comment text. It carries most of the MAT signal at almost no compute.

Both branches' outputs are added together. A CPU probe showed that TF-IDF alone already beats CodeBERT on MAT (0.920 vs 0.881 F1).

**Before running:** `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all`.

On a T4 the first output line should read `amp=torch.float16`. The step log prints s/step and a real ETA after 50 steps.
If you stop training early, the best dev checkpoint so far is already saved: skip the train cell and run the evaluation cells.
Results are saved to Google Drive if you allow the mount, so a disconnect doesn't lose the checkpoint.
"""),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    code("!pip install -q datasets joblib  # torch, transformers, scikit-learn are preinstalled on Colab"),
    md("## Settings\nEdit these, then run all. `EXTRA` takes any other `train.py` flag (see the table at the bottom)."),
    code('''
RUN_NAME = "codeberta6_len512"
ENCODER  = "huggingface/CodeBERTa-small-v1"
LAYERS   = 0        # 0 = keep all encoder layers; e.g. 4 for a cheaper model
MAX_LEN  = 512
EPOCHS   = 3
BS       = 32
EXTRA    = ""       # e.g. "--mat_pos_weight 3" or "--char_max 300000"
SAVE_TO_DRIVE = True
'''),
    code('''
import os
if SAVE_TO_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        BASE = "/content/drive/MyDrive/nlbse27_runs"
    except Exception as e:
        print("Drive not mounted, saving locally:", e)
        BASE = "/content/runs"
else:
    BASE = "/content/runs"
OUT = f"{BASE}/{RUN_NAME}"
os.makedirs(OUT, exist_ok=True)
os.makedirs("hybrid", exist_ok=True)
print("outputs ->", OUT)
'''),
    md("## Source files\nThese cells write the training code to disk. You don't need to edit them."),
    embed("model.py"),
    embed("train.py"),
    embed("evaluate.py"),
    md("## Train\nPrints loss and ETA every 50 steps, and dev F1 four times per epoch. The best dev checkpoint is kept."),
    code('!python -u hybrid/train.py --out "{OUT}" --encoder {ENCODER} --layers {LAYERS} '
         '--max_len {MAX_LEN} --epochs {EPOCHS} --bs {BS} {EXTRA} 2>&1 | grep --line-buffered -v -i warn'),
    md("""
## Official-style evaluation
* `dynamic`: length-sorted batches padded per batch (our intended inference).
* `max`: every input padded to `MAX_LEN`, as the official baseline notebook does.

Both use the official timing/GFLOPs procedure (profiler, 10 repetitions, batch size 600) on this T4.
"""),
    code('!python -u hybrid/evaluate.py --run "{OUT}" --padding dynamic 2>&1 | grep --line-buffered -v -iE "warn|USDT"'),
    code('!python -u hybrid/evaluate.py --run "{OUT}" --padding max 2>&1 | grep --line-buffered -v -iE "warn|USDT"'),
    md("## Summary vs. CodeBERT baseline"),
    code('''
import json, glob, os
BASE_F1 = {"Vulnerability": 0.939, "MAT": 0.881, "Average": 0.910}
b = json.load(open(f"{OUT}/best.json"))
print(f"checkpoint step {b['step']}  dev mean F1 {b['dev']['Average']['f1']:.4f}  thresholds {b['thresholds']}\\n")
evals = sorted(glob.glob(f"{OUT}/eval_*.json"))
test = json.load(open(evals[0]))["f1"]  # same predictions in both padding modes
print(f"{'public test':14s}{'P':>7s}{'R':>7s}{'F1':>7s}{'base':>7s}{'delta':>8s}")
for k, m in test.items():
    print(f"{k:14s}{m['precision']:7.3f}{m['recall']:7.3f}{m['f1']:7.3f}{BASE_F1[k]:7.3f}{m['f1']-BASE_F1[k]:+8.3f}")
print()
for f in evals:
    e = json.load(open(f))
    print(f"{os.path.basename(f):24s} runtime {e['runtime_s']:7.2f}s  GFLOPs {e['gflops']:>12,.0f}  "
          f"score {e['score']:.4f}")
'''),
    md("## Download the run (model, tokenizer, TF-IDF vocab, results)"),
    code('''
import shutil
zip_path = shutil.make_archive(f"/content/{RUN_NAME}", "zip", OUT)
print(zip_path, f"{os.path.getsize(zip_path)/1e6:.0f} MB")
try:
    from google.colab import files
    files.download(zip_path)
except Exception:
    pass
'''),
    md("""
## Variants to try next (put in `EXTRA` or the settings above)

| Goal | Change |
|---|---|
| Cheaper encoder (lower GFLOPs/runtime) | `LAYERS = 4` |
| Shorter inputs | `MAX_LEN = 384` |
| Stronger encoder | `ENCODER = "microsoft/unixcoder-base"`, `LAYERS = 6` |
| More MAT recall | `EXTRA = "--mat_pos_weight 3"` |
| Char n-grams in the TF-IDF branch | `EXTRA = "--char_max 300000"` |
| Quick sanity run (~5 min) | `EXTRA = "--sample 20000 --test_sample 3000"`, `EPOCHS = 1` |

Use a new `RUN_NAME` for each variant so results don't overwrite each other.
"""),
]

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}}}
with open(OUT, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", OUT)
