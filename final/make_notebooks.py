"""Writes the final-sweep notebooks into final/notebooks/ (run: python final/make_notebooks.py).

  f1_train_<run>.ipynb   one training run each; all of them can run at the same time
  f9_bench_compare.ipynb run after the f1 notebooks finish: re-scores every run, times it,
                         compares against the incumbent and picks the configuration

Every notebook embeds final/flib.py as a code cell, so a notebook is self-contained: copy it
anywhere on the server and run it. Edit flib.py / this file, then regenerate.
"""

import json
import os
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "notebooks")
LIB = open(os.path.join(HERE, "flib.py")).read()

# (run name, settings overrides). The run name is also derived inside the notebook from the
# settings, so changing SEED in a copy gives a new run folder automatically.
FT = dict(INIT="s3", EPOCHS=3, LR=5e-5, HEAD_LR=5e-4, EMB_LR=2.5e-4)
RUNS = [
    ("L4_pretrained_s1", dict(LAYERS=4, SEED=1), "Seed replicate of the incumbent S3 labels-only (seed 0 already exists)."),
    ("L4_pretrained_s2", dict(LAYERS=4, SEED=2), "Seed replicate of the incumbent S3 labels-only."),
    ("L3_pretrained_s0", dict(LAYERS=3), "3 of 6 pretrained CodeT5-small blocks: ~25% less compute than S3."),
    ("L2_pretrained_s0", dict(LAYERS=2), "2 of 6 pretrained CodeT5-small blocks: ~50% less compute than S3."),
    ("L3_s3_s0", dict(LAYERS=3, **FT), "First 3 blocks of the fine-tuned S3 student, fine-tuned again (3 epochs, half LR)."),
    ("L2_s3_s0", dict(LAYERS=2, **FT), "First 2 blocks of the fine-tuned S3 student, fine-tuned again (3 epochs, half LR)."),
    ("L2_pretrained_kd_s0", dict(LAYERS=2, KD=True),
     "L2 with distillation from the existing kd3 teacher-ensemble soft targets: does KD rescue the smallest student?"),
]

# f2: structured width pruning of the fine-tuned S3 (4 blocks) + recovery fine-tune. Counted GFLOPs per token
# per block are proportional to 4*H*64 (q,k,v,o) + 2*d_ff: 6144 for S3 (H=8, d_ff=2048).
PR = dict(INIT="prune", **{k: v for k, v in FT.items() if k != "INIT"})
PRUNE_RUNS = [
    ("L4_prune_f1024_h8_s0", dict(FFN=1024, HEADS=8, **PR), "S3 with half the FFN neurons in every block: -33% counted FLOPs."),
    ("L4_prune_f512_h8_s0", dict(FFN=512, HEADS=8, **PR), "S3 with a quarter of the FFN neurons: -50% counted FLOPs (same as L2)."),
    ("L4_prune_f1024_h4_s0", dict(FFN=1024, HEADS=4, **PR), "Half the FFN neurons and half the heads: -50% counted FLOPs (same as L2)."),
    ("L4_prune_f512_h4_s0", dict(FFN=512, HEADS=4, **PR), "A quarter of the FFN neurons and half the heads: -67% counted FLOPs."),
    ("L4_prune_f512_h6_s0", dict(FFN=512, HEADS=6, **PR),
     "A quarter of the FFN neurons, 6 of 8 heads: -58% counted FLOPs (zero-shot, heads hurt more than FFN neurons)."),
    ("L4_prune_f512_h4_skd_s0", dict(FFN=512, HEADS=4, SELF_KD=True, **PR),
     "f512_h4 recovered with distillation from the unpruned S3 itself (teacher logits take ~1 min, no 5-hour pipeline)."),
]

# Round 2: F1 levers on the chosen f512_h8, all pruned from the same S3. The errors left are labels the
# function text can't explain (see RESULTS.md), so these target variance and memorising those labels.
F1_RUNS = [
    ("L4_prune_f512_h8_s1", dict(SEED=1)),                       # seed controls: how big is noise?
    ("L4_prune_f512_h8_s2", dict(SEED=2)),
    ("L4_prune_f512_h8_ls10_s0", dict(LS=0.1)),                  # label smoothing
    ("L4_prune_f512_h8_ema_s0", dict(EMA=0.999)),                # weight moving average
    ("L4_prune_f512_h8_e6_s0", dict(EPOCHS=6)),                  # longer recovery
    ("L4_prune_f512_h8_ls10_ema_e6_s0", dict(LS=0.1, EMA=0.999, EPOCHS=6)),
]
# + the same on ALL of train, public split for checkpoint/thresholds (rules allow it). Kept out of f9's
# dev-based decision (their dev rows are training rows); same architecture, so same runtime/GFLOPs.
FULL_RUNS = [(n.replace("_s0", "_full_s0"), dict(o, FULL=True)) for n, o in
             [("L4_prune_f512_h8_s0", {}), F1_RUNS[-1]]]

KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(s).strip("\n")}


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": textwrap.dedent(s).strip("\n")}


def write(name, cells):
    for i, c in enumerate(cells):
        c["id"] = f"c{i:02d}"
        c["source"] = c["source"].splitlines(keepends=True)
    nb = {"cells": cells, "metadata": {"kernelspec": KERNEL, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
    print("wrote", os.path.relpath(path, os.path.dirname(HERE)))


COLAB_CELL = '''
import subprocess, sys
try:                                   # Colab: outputs live on Drive so a disconnect loses nothing
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    print("not on Colab: no Drive mount")
try:
    import datasets
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
'''

ENV_CELL = '''
import os, sys, time, json, gc, shutil
START = globals().get("START") or os.getcwd()      # re-running this cell must not nest folders
at = lambda p: p if (not p or os.path.isabs(p)) else os.path.join(START, p)
RUNS_ROOT = at(RUNS_ROOT) + ("_smoke" if SMOKE else "")
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU)      # before torch touches CUDA
token = HF_TOKEN or os.environ.get("HF_TOKEN", "")
if token:
    os.environ["HF_TOKEN"] = token
del token
if HF_HOME:
    os.environ["HF_HOME"] = at(HF_HOME)
os.makedirs(RUNS_ROOT, exist_ok=True)
print("python :", sys.executable)
print("outputs:", RUNS_ROOT)
print("reads  :", OLD_RUNS or "-", "(read only)")
'''


def train_notebook(run, over, why, prefix="f1_train_"):
    s = dict(LAYERS=4, INIT="pretrained", KD=False, SEED=0, EPOCHS=5, LR=1e-4, HEAD_LR=1e-3, EMB_LR=5e-4,
             FFN=0, HEADS=0, SELF_KD=False, LS=0.0, EMA=0.0, FULL=False)
    s.update(over)
    settings = f'''
    # SETTINGS ({run})
    LAYERS     = {s["LAYERS"]}           # encoder blocks kept (CodeT5-small has 6; the incumbent S3 has 4)
    # INIT: "pretrained" = first LAYERS blocks of Salesforce/codet5-small + FVT embeddings
    #       "s3"         = first LAYERS blocks (+ embeddings, head) of the fine-tuned S3 labels-only student
    #       "prune"      = like "s3", then structured width pruning (FFN neurons, heads) by Taylor importance
    INIT       = "{s["INIT"]}"
    FFN, HEADS = {s["FFN"]}, {s["HEADS"]}     # prune only: FFN neurons / heads kept per block (S3: 2048 / 8)
    PRUNE_BATCHES = 200         # prune only: train batches of 32 used to score importance
    KD         = {s["KD"]}          # True: distil from the kd3 teacher-ensemble soft targets (as in kd6)
    SELF_KD    = {s["SELF_KD"]}          # prune only: distil from the unpruned S3 student itself
    SEED       = {s["SEED"]}
    EPOCHS, BS = {s["EPOCHS"]}, 32
    LR, HEAD_LR, EMB_LR = {s["LR"]}, {s["HEAD_LR"]}, {s["EMB_LR"]}   # encoder / head / embedding table
    MAX_LEN    = 512
    LS         = {s["LS"]}          # label smoothing of the hard targets (0 = off)
    EMA        = {s["EMA"]}          # decay of a weight moving average that is evaluated and saved (0 = off)
    FULL       = {s["FULL"]}        # True: train on ALL of train; the public split picks the checkpoint and thresholds
    ALPHA, KD_T = (0.3, 0.1), 2.0   # KD only: weight of the hard loss per task, temperature

    GPU        = "0"            # CUDA_VISIBLE_DEVICES (Colab has one GPU: keep "0")
    RUNS_ROOT  = "/content/drive/MyDrive/nlbse27_runs/final"   # outputs: RUNS_ROOT/<run name>/
    # earlier runs, READ ONLY: copy S3_RUN (tokenizer, encoder, head.pt) and kd3_soft_targets/ here
    # from the server's kd_work/runs
    OLD_RUNS   = "/content/drive/MyDrive/nlbse27_runs/kd_work_runs"
    S3_RUN     = "kd_student_S3_codet5s_L4_len512_domtok_labels_seed0"   # domain tokenizer (+ weights if INIT="s3")
    SOFT_TARGETS = "kd3_soft_targets/soft_targets.npz"                  # under OLD_RUNS; KD only
    HF_TOKEN   = ""   # "" = use $HF_TOKEN if set. Never commit it filled in.
    HF_HOME    = ""   # optional Hugging Face cache folder
    DATA_DIR   = ""   # optional load_from_disk() folder from preprocessing/preprocess.py ("" = download)
    SMOKE      = False   # True: a few-minute end-to-end check on 3,000 rows into RUNS_ROOT + "_smoke"
    '''
    cells = [
        md(f'''
        # {prefix.split("_")[0]} · {run}

        {why}

        One training run of the final sweep. Every notebook is independent. On Colab, run them one
        after another on a T4 runtime (or in separate runtimes at once). When they have all finished,
        run `f9_bench_compare` to time them and pick the configuration.

        * **Reads** (never writes) the earlier runs in `OLD_RUNS`: the domain tokenizer of the S3
          student, its weights when `INIT = "s3"`, and the kd3 soft targets when `KD = True`.
        * **Writes** only to `RUNS_ROOT/<run name>/`: `model.pt`, `best.json`, `result.json`,
          dev/validation probabilities, `train.log` (`tail -f` it) and `export/` (encoder,
          head, tokenizer, `model_config.json`).
        * **Resumes** from `last.pt` (on Drive) if the runtime disconnects: *Run all* again. A finished
          run (`result.json` present) is not retrained.
        * No regex post-processing: the one model predicts both labels (on dev the regex OR added
          0.0000 MAT F1 to S3).
        '''),
        md("## Colab"),
        code(COLAB_CELL),
        md("## Settings"),
        code(settings),
        md("## Environment"),
        code(ENV_CELL),
        md("## Library\nGenerated from `final/flib.py` by `final/make_notebooks.py`; edit it there."),
        code(LIB),
        md("## Data and tokenizer"),
        code('''
        CONFIG = (f"L{LAYERS}_prune_f{FFN}_h{HEADS}" if INIT == "prune" else f"L{LAYERS}_{INIT}") + \
                 ("_kd" if KD else "") + ("_skd" if SELF_KD else "") + (f"_ls{round(LS * 100)}" if LS else "") + \
                 ("_ema" if EMA else "") + (f"_e{EPOCHS}" if INIT == "prune" and EPOCHS != 3 else "") + ("_full" if FULL else "")
        RUN = f"{CONFIG}_s{SEED}"
        OUT = os.path.join(RUNS_ROOT, RUN)
        guard_path(OUT, OLD_RUNS)
        os.makedirs(OUT, exist_ok=True)
        sys.stdout = Tee(os.path.join(OUT, "train.log"))
        print(f"== {RUN} ==  ({time.strftime('%Y-%m-%d %H:%M')})")
        device, amp = setup(SEED)
        assert device.type == "cuda" or SMOKE, "no GPU: Runtime > Change runtime type > T4 GPU"

        S3_DIR = os.path.join(OLD_RUNS, S3_RUN)
        tok_src = os.path.join(S3_DIR, "tokenizer")
        assert os.path.exists(os.path.join(tok_src, "tokenizer.json")), f"domain tokenizer not found in {tok_src}"
        tok = load_tok(tok_src)
        PAD = tok.pad_token_id

        MAXLEN = 128 if SMOKE else MAX_LEN
        d = load_data(DATA_DIR, sample=3000 if SMOKE else 0, test_sample=1000 if SMOKE else 0)
        Xtr, Xdev = rows(d, d["idx_tr"]), rows(d, d["idx_dev"])
        Ytr, Ydev = d["Y"][d["idx_tr"]], d["Y"][d["idx_dev"]]
        if FULL:   # allowed by the rules: the public split is for "model tuning, selection, and validation"
            Xtr, Ytr = Xtr + Xdev, np.concatenate([Ytr, Ydev])
            Xdev, Ydev = d["Xte"], d["Yte"]
            print(f"FULL: training on all {len(Xtr)} train rows; checkpoint and thresholds from the public split")
        t = time.time()
        S_tr, S_dev = pretokenize(tok, Xtr, MAXLEN), pretokenize(tok, Xdev, MAXLEN)
        L = np.array([len(x) for x in S_dev])
        print(f"tokenised in {time.time() - t:.0f}s | dev mean {L.mean():.1f} tokens, {100 * (L >= MAXLEN).mean():.2f}% truncated")
        DONE = os.path.exists(os.path.join(OUT, "result.json"))
        if DONE:
            print("result.json exists: this run is finished; the cells below only reload and re-export it.")
        '''),
        md("## Model"),
        code('''
        import torch, torch.nn as nn
        set_seed(SEED)
        if INIT == "pretrained":
            model = make_classifier(build_encoder(BASE_ID))
            truncate_layers(model.encoder, LAYERS)
            old = model.encoder.get_input_embeddings().weight.data.clone()
            W = fvt_embeddings(old, codet5_bpe(BASE_ID), tok)
            emb = nn.Embedding(W.shape[0], W.shape[1]); emb.weight.data.copy_(W)
            model.encoder.set_input_embeddings(emb); model.encoder.config.vocab_size = W.shape[0]
        elif INIT in ("s3", "prune"):
            model = make_classifier(build_encoder(os.path.join(S3_DIR, "encoder")))
            model.head.load_state_dict(torch.load(os.path.join(S3_DIR, "head.pt"), map_location="cpu"))
            truncate_layers(model.encoder, LAYERS)
            print("init from", S3_DIR)
        else:
            raise ValueError(INIT)
        model = model.to(device)
        Ztr = None
        if INIT == "prune":
            if SELF_KD:   # teacher = the unpruned S3 student, logits on the train rows (before pruning it)
                t = time.time()
                Ztr = predict_logits(PackedT5(model, MAXLEN), S_tr, PAD, device, amp, bs=600)
                print(f"self-KD teacher logits on {len(S_tr)} train rows in {time.time() - t:.0f}s")
            imp_path = os.path.join(OUT, "importance.pt")   # reused on resume, so the kept units don't change
            if os.path.exists(imp_path):
                imp = torch.load(imp_path)
            else:
                t = time.time()
                imp = taylor_importance(model, S_tr, Ytr, PAD, device, n_batches=8 if SMOKE else PRUNE_BATCHES,
                                        seed=SEED)
                torch.save(imp, imp_path)
                print(f"Taylor importance in {time.time() - t:.0f}s")
            print("head importance share:", (imp["head"] / imp["head"].sum()).numpy().round(3))
            kept = prune_encoder(model.encoder, imp, FFN, HEADS)
            save_json(kept, os.path.join(OUT, "pruned_units.json"))
            print(f"pruned to d_ff={model.encoder.config.d_ff}, heads={model.encoder.config.num_heads}")
        print(f"model: {n_layers(model.encoder)} blocks, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params "
              f"(embedding {model.encoder.get_input_embeddings().weight.numel() / 1e6:.1f}M)")
        '''),
        md("## Soft targets (KD only)"),
        code('''
        if KD:
            st_path = os.path.join(OLD_RUNS, SOFT_TARGETS)
            st = np.load(st_path)
            full = dict(zip(st["idx"].tolist(), st["z"]))
            Ztr = np.array([full.get(i, (np.nan, np.nan)) for i in d["idx_tr"]], np.float32)
            print(f"soft targets {st_path}: cover {100 * (~np.isnan(Ztr[:, 0])).mean():.1f}% of train rows")
        '''),
        md("## Train"),
        code('''
        t_train = time.time()
        if DONE:
            model.load_state_dict(torch.load(os.path.join(OUT, "model.pt"), map_location=device))
        else:
            train_classifier(model, S_tr, Ytr, S_dev, Ydev, PAD, device, amp, OUT, epochs=EPOCHS, bs=BS, lr=LR,
                             head_lr=HEAD_LR, emb_lr=EMB_LR, seed=SEED, Ztr=Ztr, alpha=ALPHA, T=KD_T,
                             max_steps=40 if SMOKE else 0, log_every=10 if SMOKE else 200, label_smooth=LS, ema=EMA)
        train_min = (time.time() - t_train) / 60
        '''),
        md("## Evaluate, check the padding-robust wrapper, export\n"
           "Thresholds are chosen on dev; the public validation split is only scored. Timing is done "
           "later by `f9` (runs sharing a GPU can't be timed fairly)."),
        code('''
        model.eval()
        robust = PaddingRobust(model, MAXLEN).eval()
        packed = PackedT5(model, MAXLEN).eval()     # same logits, no padding in the linear layers
        Pdev = sigmoid(predict_logits(packed, S_dev, PAD, device, amp, bs=600))
        thr = best_thresholds(Ydev, Pdev)
        S_te = pretokenize(tok, d["Xte"], MAXLEN)
        Pte = sigmoid(predict_logits(packed, S_te, PAD, device, amp, bs=600))
        res_dev, res_te = scores(Ydev, Pdev, thr), scores(d["Yte"], Pte, thr)
        eq = max(check_equivalence(model, robust, S_te, PAD, device, max_len=MAXLEN),
                 check_equivalence(model, packed, S_te, PAD, device, max_len=MAXLEN))
        print(f"thresholds {thr} | PaddingRobust/PackedT5 vs plain (fp32, padded to {MAXLEN}): max |dlogit| = {eq:.2e}")
        assert eq < 1e-3, "a wrapper changed the predictions"
        print("dev:"); print(score_table(res_dev))
        print("validation (public test split):"); print(score_table(res_te))

        best = json.load(open(os.path.join(OUT, "best.json")))
        cfg = dict(name=RUN, config=CONFIG, layers=LAYERS, init=INIT, kd=KD, self_kd=SELF_KD, seed=SEED, max_len=MAXLEN,
                   d_ff=model.encoder.config.d_ff, num_heads=model.encoder.config.num_heads,
                   thresholds=thr, normalize_whitespace=True, chunk_tokens=robust.chunk_tokens,
                   max_rows=robust.max_rows, bin_width=robust.bin_width)
        np.save(os.path.join(OUT, "dev_probs.npy"), Pdev.astype(np.float32))
        np.save(os.path.join(OUT, "dev_labels.npy"), Ydev)
        np.save(os.path.join(OUT, "val_probs.npy"), Pte.astype(np.float32))
        export_run(OUT, model, tok, cfg)
        if not DONE:
            save_json(dict(cfg, best_step=best["step"], epochs=EPOCHS, lr=[LR, HEAD_LR, EMB_LR], dev=res_dev,
                           validation=res_te, equivalence_max_abs_diff=eq, train_minutes=train_min,
                           params_m=sum(p.numel() for p in model.parameters()) / 1e6, hardware=hardware(),
                           smoke=SMOKE), os.path.join(OUT, "result.json"))
            if os.path.exists(os.path.join(OUT, "last.pt")):
                os.remove(os.path.join(OUT, "last.pt"))   # optimizer state, only needed for resuming
        print(f"== {RUN} done: dev mean F1 {res_dev['Average']['f1']:.4f} | validation mean F1 {res_te['Average']['f1']:.4f}")
        '''),
    ]
    write(f"{prefix}{run}.ipynb", cells)


def bench_notebook():
    cells = [
        md('''
        # f9 · bench and compare the final sweep

        Run this **after every `f1_train_*` notebook has finished**, with the GPU to itself.

        1. Finds every exported run under `RUNS_ROOT` and the earlier S3 students in `OLD_RUNS`
           (copied into `RUNS_ROOT/_legacy/` as exports; the originals are only read).
        2. Re-scores each one through the `PaddingRobust` wrapper: dev (thresholds chosen there) and
           the public validation split (scored only).
        3. Times each one the official way (profiler + 10 repetitions inside the timed region) in
           `MODES`:
           * `sorted600`: our own inference (length-sorted batches of 600).
           * `max600`: inputs padded to 512 in their original order, batches of 600, i.e. if the
             organisers batch and pad it themselves. The wrapper keeps this close to `sorted600`
             (≈1.10× its FLOPs, against 3.4× for an unwrapped model).
           * The incumbent is also timed **without** the wrapper, every input padded to 512 (in
             batches of 64 so its attention fits in memory): the old 0.950 → 0.917 drop.
        4. Compares configurations: mean ± std over seeds, a paired bootstrap on dev against the
           incumbent, and the composite score. **The choice uses dev F1 only**; the validation
           numbers are for the paper.
        5. Zips the chosen configuration and the incumbent (`t4_bundle.zip`) for timing on a T4.

        **Where to run it.** GFLOPs are exact anywhere. Runtime only counts on a T4: on the shared
        server it is a rough number, so off a T4 the score uses a runtime *estimated* from GFLOPs
        (scaled from S3's measured T4 numbers). For final numbers, upload `t4_bundle.zip` to
        Colab/Kaggle (T4), unzip it to `RUNS_ROOT`, set `OLD_RUNS = ""`, and run this notebook again.
        '''),
        md("## Colab"),
        code(COLAB_CELL),
        md("## Settings"),
        code('''
        RUNS_ROOT = "/content/drive/MyDrive/nlbse27_runs/final"   # where the f1/f2 notebooks wrote
        OLD_RUNS  = "/content/drive/MyDrive/nlbse27_runs/kd_work_runs"   # READ ONLY; holds the LEGACY folders
        LEGACY    = {               # earlier students to include: run folder under OLD_RUNS -> (config, seed)
            "kd_student_S3_codet5s_L4_len512_domtok_labels_seed0": ("L4_pretrained", 0),
            "kd_student_S3_codet5s_L4_len512_domtok_kd_seed0": ("L4_pretrained_kd", 0),
        }
        INCUMBENT = "L4_pretrained_s0"   # current best: S3 labels-only, seed 0
        # "<wrapper>:<mode>": wrapper = packed (PackedT5, no padding in the linear layers) or robust (PaddingRobust)
        # on a T4, robust beat packed (L4: 21.4 s / 116.6k GF vs 26.7 s / 124.7k GF); each mode costs ~13 min per run
        MODES     = ["robust:sorted600", "robust:max600"]   # add "packed:sorted600" or ":dynamic64" to compare
        SELECT_MODE = "robust:sorted600"   # inference used for the decision
        REPS      = 10
        BENCH     = True     # False: F1 only (no timing)
        TIME_PLAIN = False   # True: also time the incumbent WITHOUT the wrapper, every input padded to 512 (slow)
        T4_REF    = {"runtime_s": 25.8, "gflops": 115929.1}   # S3 KD on a Colab T4, dynamic64 (RESULTS.md)
        N_BOOT    = 1000
        MAKE_BUNDLE = False   # True only when this runs off a T4 and must be re-timed on one
        INCLUDE_SMOKE = False    # True: also pick up runs in RUNS_ROOT + "_smoke"

        GPU       = "0"
        HF_TOKEN  = ""
        HF_HOME   = ""
        DATA_DIR  = ""
        SMOKE     = False   # True: 1,000 validation rows, 2 reps (quick check of this notebook)
        '''),
        md("## Environment"),
        code(ENV_CELL),
        md("## Library\nGenerated from `final/flib.py` by `final/make_notebooks.py`; edit it there."),
        code(LIB),
        md("## Collect runs"),
        code('''
        import glob, hashlib
        import pandas as pd
        sys.stdout = Tee(os.path.join(RUNS_ROOT, "f9.log"))
        print(f"== f9 ({time.strftime('%Y-%m-%d %H:%M')}) ==")
        device, amp = setup(0)
        ON_T4 = device.type == "cuda" and "T4" in torch.cuda.get_device_name(0)
        print("on a T4:", ON_T4, "| runtime used for the score:", "measured" if ON_T4 else "estimated from GFLOPs")

        # legacy students -> RUNS_ROOT/_legacy/<config>_s<seed>/export (copies; originals are only read)
        if OLD_RUNS:
            for folder, (config, seed) in LEGACY.items():
                src = os.path.join(OLD_RUNS, folder)
                dst = os.path.join(RUNS_ROOT, "_legacy", f"{config}_s{seed}", "export")
                guard_path(dst, OLD_RUNS)
                if os.path.exists(os.path.join(dst, "model_config.json")) or not os.path.isdir(src):
                    continue
                os.makedirs(dst, exist_ok=True)
                for f in ["encoder", "tokenizer"]:
                    shutil.copytree(os.path.join(src, f), os.path.join(dst, f), dirs_exist_ok=True)
                shutil.copy(os.path.join(src, "head.pt"), dst)
                r = json.load(open(os.path.join(src, "student_result.json")))
                save_json(dict(name=f"{config}_s{seed}", config=config, layers=r["config"]["layers"], init="pretrained",
                               kd=r["variant"] == "kd", seed=seed, max_len=r["config"]["max_len"],
                               thresholds=r["thresholds"], normalize_whitespace=True, legacy_source=src),
                          os.path.join(dst, "model_config.json"))
                print("copied legacy", folder, "->", dst)

        roots = [RUNS_ROOT] + ([RUNS_ROOT + "_smoke"] if INCLUDE_SMOKE else [])
        RUNS = sorted({os.path.dirname(os.path.dirname(p)) for r in roots
                       for p in glob.glob(os.path.join(r, "**", "export", "model_config.json"), recursive=True)})
        print(f"{len(RUNS)} runs:", [os.path.relpath(r, RUNS_ROOT) for r in RUNS])
        assert RUNS, "no exported runs found"

        d = load_data(DATA_DIR, sample=3000 if SMOKE else 0, test_sample=1000 if SMOKE else 0)
        Xdev, Ydev = rows(d, d["idx_dev"]), d["Y"][d["idx_dev"]]
        '''),
        md("## Score and time every run"),
        code('''
        _tok_cache = {}
        def tokenised(tok, path, max_len):
            key = (hashlib.md5(open(os.path.join(path, "export", "tokenizer", "tokenizer.json"), "rb").read()).hexdigest(), max_len)
            if key not in _tok_cache:
                _tok_cache[key] = (pretokenize(tok, Xdev, max_len), pretokenize(tok, d["Xte"], max_len))
            return _tok_cache[key]

        reps = 2 if SMOKE else REPS
        CACHE = os.path.join(RUNS_ROOT, "_f9_cache")   # one file per finished run, so a restart resumes
        os.makedirs(CACHE, exist_ok=True)
        rows_out, probs = [], {}
        for path in RUNS:
            ex = os.path.join(path, "export")
            name = json.load(open(os.path.join(ex, "model_config.json")))["name"]
            key = dict(modes=MODES if BENCH else [], reps=reps, plain=bool(TIME_PLAIN and name == INCUMBENT),
                       smoke=SMOKE, head=hashlib.md5(open(os.path.join(ex, "head.pt"), "rb").read()).hexdigest())
            cf = os.path.join(CACHE, name)
            old = json.load(open(cf + ".json"))["key"] if os.path.exists(cf + ".json") else None
            drop = lambda k: {a: b for a, b in k.items() if a not in ("mtime", "head")}
            if old == key or (old and "mtime" in old and drop(old) == drop(key)):   # "mtime": entries from round 1
                c = json.load(open(cf + ".json"))
                rows_out.append(c["row"]); probs[name] = (np.load(cf + ".npy"), c["thr"])
                print(f"{name:24s} cached: dev {c['row']['dev_f1']:.4f} val {c['row']['val_f1']:.4f}")
                continue
            clf, tok, cfg = load_run(path, device)
            name, ml = cfg["name"], cfg["max_len"]
            S_dev, S_te = tokenised(tok, path, ml)
            robust = PaddingRobust(clf, ml).eval()
            wrap = {"robust": robust, "packed": PackedT5(clf, ml).eval()}
            Pdev = sigmoid(predict_logits(wrap["packed"], S_dev, tok.pad_token_id, device, amp, bs=600))
            thr = best_thresholds(Ydev, Pdev)
            r_dev = scores(Ydev, Pdev, thr)
            eq = max(check_equivalence(clf, w, S_te, tok.pad_token_id, device, max_len=ml) for w in wrap.values())
            row = dict(run=name, config=cfg["config"], seed=cfg["seed"], layers=cfg["layers"],
                       d_ff=clf.encoder.config.d_ff, heads=clf.encoder.config.num_heads,
                       params_m=sum(p.numel() for p in clf.parameters()) / 1e6, thr=thr, eq_max_diff=eq,
                       dev_vuln=r_dev["Vulnerability"]["f1"], dev_mat=r_dev["MAT"]["f1"], dev_f1=r_dev["Average"]["f1"])
            Pte = None
            if BENCH:
                for mode in MODES:
                    w, m_ = mode.split(":")
                    P, rt, gf = benchmark(wrap[w], S_te, tok.pad_token_id, device, amp, m_, reps, ml)
                    Pte = P if Pte is None else Pte
                    row[f"{mode}_runtime"], row[f"{mode}_gflops"] = rt, gf
                if name == INCUMBENT and TIME_PLAIN:
                    _, rt, gf = benchmark(clf, S_te, tok.pad_token_id, device, amp, "max64", reps, ml)
                    row["max_plain_runtime"], row["max_plain_gflops"] = rt, gf
            if Pte is None:
                Pte = sigmoid(predict_logits(wrap["packed"], S_te, tok.pad_token_id, device, amp, bs=600))
            r_te = scores(d["Yte"], Pte, thr)
            row.update(val_vuln=r_te["Vulnerability"]["f1"], val_mat=r_te["MAT"]["f1"], val_f1=r_te["Average"]["f1"])
            probs[name] = (Pdev, thr)
            rows_out.append(row)
            np.save(cf + ".npy", Pdev); save_json(dict(key=key, row=row, thr=thr), cf + ".json")
            print(f"{name:24s} dev {row['dev_f1']:.4f} val {row['val_f1']:.4f} eq {eq:.1e} " + " ".join(
                f"| {m} {row.get(m + '_runtime', float('nan')):.1f}s {row.get(m + '_gflops', float('nan')):,.0f} GF"
                for m in (MODES if BENCH else [])), flush=True)
            del clf, robust, wrap; gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        R = pd.DataFrame(rows_out).set_index("run")
        R.to_csv(os.path.join(RUNS_ROOT, "f9_runs.csv"))
        '''),
        md("## Composite scores\n"
           "`rt_used` is the measured runtime on a T4, otherwise an estimate: "
           "`T4_REF runtime × GFLOPs / T4_REF GFLOPs`. `score_val` uses the validation F1 (public "
           "split), `score_dev` the dev F1. `x2` = the same with runtime and GFLOPs doubled (hidden set "
           "is 2× the public one, if the totals scale with it)."),
        code('''
        def add_scores(R, mode):
            g = R[f"{mode}_gflops"]
            rt = R[f"{mode}_runtime"] if ON_T4 else T4_REF["runtime_s"] * g / T4_REF["gflops"]
            R[f"{mode}_rt_used"] = rt
            for split in ["dev", "val"]:
                R[f"{mode}_score_{split}"] = [composite(f, r, x) for f, r, x in zip(R[f"{split}_f1"], rt, g)]
                R[f"{mode}_score_{split}_x2"] = [composite(f, 2 * r, 2 * x) for f, r, x in zip(R[f"{split}_f1"], rt, g)]
        if BENCH:
            for m in MODES:
                add_scores(R, m)
        if BENCH and INCUMBENT in R.index and "max_plain_gflops" in R:
            g = R.loc[INCUMBENT, "max_plain_gflops"]
            rt = R.loc[INCUMBENT, "max_plain_runtime"] if ON_T4 else T4_REF["runtime_s"] * g / T4_REF["gflops"]
            print(f"incumbent WITHOUT the wrapper, every input padded to 512: {g:,.0f} GFLOPs, runtime {rt:.1f}s -> "
                  f"score_val {composite(R.loc[INCUMBENT, 'val_f1'], rt, g):.4f}")
        cols = ["config", "seed", "layers", "dev_f1", "val_f1"] + ([c for m in MODES for c in
                (f"{m}_gflops", f"{m}_rt_used", f"{m}_score_val", f"{m}_score_val_x2")] if BENCH else [])
        pd.set_option("display.width", 250)
        print(R[cols].round(4).sort_values("dev_f1", ascending=False).to_string())
        '''),
        md("## Configurations: seeds, paired bootstrap on dev, decision"),
        code('''
        agg = {"dev_f1": ["mean", "std", "count"], "val_f1": ["mean", "std"]}
        if BENCH:
            agg.update({f"{SELECT_MODE}_gflops": "mean", f"{SELECT_MODE}_rt_used": "mean"})
        C = R.groupby("config").agg(agg)
        C.columns = ["_".join(c) for c in C.columns]
        if BENCH:
            C["score_dev"] = [composite(f, r, g) for f, r, g in zip(C["dev_f1_mean"], C[f"{SELECT_MODE}_rt_used_mean"],
                                                                     C[f"{SELECT_MODE}_gflops_mean"])]
            C["score_dev_x2"] = [composite(f, 2 * r, 2 * g) for f, r, g in zip(C["dev_f1_mean"], C[f"{SELECT_MODE}_rt_used_mean"],
                                                                               C[f"{SELECT_MODE}_gflops_mean"])]
            C["score_val"] = [composite(f, r, g) for f, r, g in zip(C["val_f1_mean"], C[f"{SELECT_MODE}_rt_used_mean"],
                                                                    C[f"{SELECT_MODE}_gflops_mean"])]

        # paired bootstrap on dev: every run vs the incumbent (same dev rows, each with its own dev thresholds)
        boot = {}
        if INCUMBENT in probs:
            Pi, ti = probs[INCUMBENT]
            for name, (P, t) in probs.items():
                if name != INCUMBENT:
                    boot[name] = paired_bootstrap(Ydev, P, t, Pi, ti, n=2 if SMOKE else N_BOOT)
            R["dev_diff_vs_incumbent"] = [boot.get(n, {}).get("diff", 0.0) for n in R.index]
            R["p_not_better"] = [boot.get(n, {}).get("p_not_better", float("nan")) for n in R.index]
            print(R[["config", "dev_f1", "dev_diff_vs_incumbent", "p_not_better"]].round(4).to_string())

        key = "score_dev" if BENCH else "dev_f1_mean"
        C = C.sort_values(key, ascending=False)
        print(); print(C.round(4).to_string())
        CHOSEN = C.index[0]
        n_seeds = int(C.loc[CHOSEN, "dev_f1_count"])
        print(f"\\nchosen configuration (by {key}): {CHOSEN}  ({n_seeds} seed(s))")
        if n_seeds < 3:
            print(f"!! only {n_seeds} seed(s) for {CHOSEN}: open its f1 notebook, set SEED = 1 (then 2), run it, "
                  "then re-run this notebook before trusting the choice.")
        decision = dict(chosen=CHOSEN, key=key, on_t4=ON_T4, select_mode=SELECT_MODE, configs=C.reset_index().to_dict("records"),
                        runs=R.reset_index().to_dict("records"), bootstrap_vs_incumbent=boot)
        save_json(decision, os.path.join(RUNS_ROOT, "f9_decision.json"))
        print("saved", os.path.join(RUNS_ROOT, "f9_decision.json"))
        '''),
        md("## Bundle for the T4\n"
           "Exports of the chosen configuration (all seeds) and the incumbent, for timing on a "
           "Colab/Kaggle T4 with this same notebook."),
        code('''
        if MAKE_BUNDLE and not SMOKE:
            import zipfile
            keep = [p for p in RUNS if os.path.basename(p) in set(R.index[(R["config"] == CHOSEN)]) | {INCUMBENT}]
            zpath = os.path.join(RUNS_ROOT, "t4_bundle.zip")
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
                for p in keep:
                    for root, _, files in os.walk(os.path.join(p, "export")):
                        for f in files:
                            full = os.path.join(root, f)
                            z.write(full, os.path.relpath(full, RUNS_ROOT))
            print(f"{zpath}: {len(keep)} runs, {os.path.getsize(zpath) / 2**20:.0f} MiB")
        '''),
    ]
    write("f9_bench_compare.ipynb", cells)


def scripts_from_notebooks():
    """Code cells of every generated notebook, as plain Python: the Colab cell dropped, the embedded
    library replaced by an import. Element 0 is the settings cell."""
    out = {}
    for f in sorted(os.listdir(OUT)):
        if not f.endswith(".ipynb") or f.startswith("colab_all"):
            continue
        cells = ["".join(c["source"]) for c in json.load(open(os.path.join(OUT, f)))["cells"] if c["cell_type"] == "code"]
        cells = ["from flib import *" if "def load_data(" in c else c for c in cells if "drive.mount" not in c]
        out[f[:-len(".ipynb")]] = cells
    return out


def colab_all_notebook():
    prune = [r for r, _, _ in PRUNE_RUNS]
    cells = [
        md(f'''
        # colab_all · the whole final sweep in one notebook

        **Kaggle:** *File → Import notebook*, then in the right panel set *Accelerator* to **GPU T4 x2** and
        turn **Internet on**. To keep earlier progress, attach it with *Add Input* (a dataset holding a
        `nlbse27_runs/` folder): it is copied in and every finished stage is skipped. Click **Save Version → Save & Run All (Commit)**: it runs in the background
        (the browser can be closed) for up to 12 h; the whole sweep takes about 6 h. Results are in the
        version's *Output* tab under `nlbse27_runs/final/`.

        **Colab:** choose a **T4 GPU** runtime and use *Run all*; outputs go to Google Drive.

        Nothing else is needed: the data and CodeT5-small come from the Hugging Face Hub, and everything
        else is built here.

        1. **Domain tokenizer** (byte-level BPE, 32k vocab, trained on the train portion; CPU, a few minutes).
        2. **S3 base model** `L4_pretrained_s0`: 4 CodeT5-small blocks + FVT embeddings, labels only,
           5 epochs. This is the incumbent and the starting point of every prune run (~1–1.5 h).
        3. **Prune runs** (`RUNS`): Taylor-importance width pruning of S3 + 3 recovery epochs (~40 min each).
        4. **f9**: re-scores, times (official way, on the T4) and compares every run, and picks one.
           Its decision is `{{ROOT}}/final/f9_decision.json`; the table is `f9_runs.csv`.

        **Disconnects (Colab).** Everything is written to Google Drive (`ROOT`). After a disconnect or a
        session limit, reconnect and *Run all* again: finished stages are skipped and training resumes
        from `last.pt`.

        Logs: `{{ROOT}}/final/_logs/<run>.log` and `{{ROOT}}/final/<run>/train.log`.
        Generated by `final/make_notebooks.py`; edit it there.
        '''),
        code(COLAB_CELL + 'subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])'),
        md("## Settings"),
        code(f'''
        import os   # everything is written under ROOT: Kaggle's output folder, or Google Drive on Colab
        ROOT     = "/kaggle/working/nlbse27_runs" if os.path.isdir("/kaggle/working") else "/content/drive/MyDrive/nlbse27_runs"
        RUNS     = {prune!r}
        F1_RUNS  = {F1_RUNS!r}
        FULL_RUNS = {FULL_RUNS!r}
        EXTRA    = []    # optional depth runs before pruning, e.g. ["L3_pretrained_s0", "L2_pretrained_s0", "L2_s3_s0"]
        HF_TOKEN = ""    # optional; everything used is public
        SMOKE    = False # True: the whole chain on 3,000 rows in a few minutes, into *_smoke folders
        '''),
        md("## Code\nThe run scripts are the `f1`/`f2`/`f9` notebooks' code, embedded."),
        code(f"FLIB = {LIB!r}\n\nSCRIPTS = {scripts_from_notebooks()!r}\n"),
        code('''
        import os, sys, subprocess, time, gc
        WORK = "/content/final_work" if os.path.isdir("/content") else os.path.abspath("final_work")
        os.makedirs(WORK, exist_ok=True)
        open(os.path.join(WORK, "flib.py"), "w").write(FLIB)
        import glob, shutil   # Kaggle: earlier progress attached as an input dataset -> copied into ROOT once
        for src in sorted(glob.glob("/kaggle/input/**/nlbse27_runs", recursive=True),   # newest progress first
                  key=lambda p: not os.path.exists(f"{p}/final/f9_decision.json"))[:1]:
            if not os.path.exists(f"{ROOT}/final"):
                shutil.copytree(src, ROOT, dirs_exist_ok=True)
                print("restored earlier progress from", src)
        SUFFIX = "_smoke" if SMOKE else ""
        FINAL = f"{ROOT}/final"                  # the run scripts append SUFFIX themselves
        BASE = f"{ROOT}/base{SUFFIX}"
        LOGS = f"{FINAL}{SUFFIX}/_logs"
        os.makedirs(LOGS, exist_ok=True)

        def run(script, name, gpu="0", echo=True, **over):
            """Runs one embedded notebook as a Python subprocess (frees GPU memory between runs)."""
            over.setdefault("RUNS_ROOT", FINAL)
            if name != "f9" and os.path.exists(f"{over['RUNS_ROOT']}{SUFFIX}/{name}/result.json"):
                print(f"{name}: finished earlier, skipped"); return True
            over.update(SMOKE=SMOKE, HF_TOKEN=HF_TOKEN, GPU=gpu)
            cells = SCRIPTS[script]
            src = "\\n\\n".join([cells[0], "\\n".join(f"{k} = {v!r}" for k, v in over.items())] + cells[1:])
            path = os.path.join(WORK, f"{name}.py")
            open(path, "w").write(src)
            print(f"\\n===== {name}  ({time.strftime('%Y-%m-%d %H:%M')}) =====", flush=True)
            with open(f"{LOGS}/{name}.log", "a") as lf:
                p = subprocess.Popen([sys.executable, "-u", path], cwd=WORK, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                for line in p.stdout:
                    lf.write(line); lf.flush()
                    if echo or line.startswith("=="):
                        print(line if echo else f"[{name}] {line}", end="", flush=True)
            if p.wait():
                print(f"!! {name} failed (exit {p.returncode}); full log: {LOGS}/{name}.log", flush=True)
            return p.returncode == 0

        def run_many(jobs):
            """jobs: (script, name, overrides). One job per GPU at a time (Kaggle T4 x2 runs two at once).
            Only start/finish lines are printed; each job's full output is in LOGS/<name>.log."""
            import queue, concurrent.futures as cf
            n = max(1, len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()))
            gpus = queue.Queue(); [gpus.put(str(i)) for i in range(n)]
            def one(job):
                g = gpus.get()
                try:
                    return run(job[0], job[1], gpu=g, echo=n == 1, **job[2])
                finally:
                    gpus.put(g)
            print(f"{len(jobs)} jobs on {n} GPU(s)")
            with cf.ThreadPoolExecutor(n) as ex:
                ok = list(ex.map(one, jobs))
            return [j[1] for j, o in zip(jobs, ok) if not o]
        '''),
        md("## 1 · Domain tokenizer"),
        code('''
        TOK = f"{BASE}/domtok/tokenizer"
        if os.path.exists(f"{TOK}/tokenizer.json"):
            print("tokenizer exists:", TOK)
        else:
            sys.path.insert(0, WORK)
            from flib import load_data, rows
            from tokenizers import Tokenizer, models, pre_tokenizers, decoders, processors, trainers
            from transformers import PreTrainedTokenizerFast
            t = time.time()
            d = load_data("", sample=3000 if SMOKE else 0)       # same split as every run
            Xtr = rows(d, d["idx_tr"])                           # train portion only
            SPECIALS = ["<pad>", "<s>", "</s>", "<unk>", "<mask>"]
            tk = Tokenizer(models.BPE(unk_token="<unk>"))
            tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tk.train_from_iterator(Xtr, trainers.BpeTrainer(
                vocab_size=32000, min_frequency=2, special_tokens=SPECIALS,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False), length=len(Xtr))
            assert [tk.token_to_id(s) for s in SPECIALS] == [0, 1, 2, 3, 4]
            tk.decoder = decoders.ByteLevel()
            tk.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)])
            PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="</s>", bos_token="<s>",
                                    unk_token="<unk>", mask_token="<mask>", model_max_length=512).save_pretrained(TOK)
            print(f"tokenizer: vocab {tk.get_vocab_size()} in {time.time() - t:.0f}s -> {TOK}")
            del d, Xtr; gc.collect()
        '''),
        md("## 2 · S3 base model (incumbent)"),
        code('''
        assert run("f1_train_L4_pretrained_s1", "L4_pretrained_s0", SEED=0, OLD_RUNS=BASE, S3_RUN="domtok"), \\
            "the S3 base model failed, and every prune run starts from it: see the log above"
        S3 = f"{FINAL}{SUFFIX}/L4_pretrained_s0"
        '''),
        md("## 3 · Extra depth runs and prune runs\nA failed run is reported and skipped; the rest carry on."),
        code('''
        failed = [n for n in EXTRA if not run(f"f1_train_{n}", n, OLD_RUNS=S3, S3_RUN="export")]
        failed += run_many([(f"f2_prune_{n}", n, dict(OLD_RUNS=S3, S3_RUN="export")) for n in RUNS])
        print("failed:", failed or "none")
        '''),
        md("## 3b · F1 round: seeds, label smoothing, weight averaging, longer recovery, all of train\n"
           "Every job prunes the same S3 to f512_h8. `F1_RUNS` are compared on dev by f9. `FULL_RUNS` train "
           "on all of train and pick checkpoint/thresholds on the public split; they are written to "
           "`final_full/` so f9's dev-based choice can't see them (their dev rows were trained on)."),
        code('''
        failed = run_many([("f2_prune_L4_prune_f512_h8_s0", n, dict(o, OLD_RUNS=S3, S3_RUN="export")) for n, o in F1_RUNS] +
                          [("f2_prune_L4_prune_f512_h8_s0", n, dict(o, OLD_RUNS=S3, S3_RUN="export", RUNS_ROOT=f"{ROOT}/final_full"))
                           for n, o in FULL_RUNS])
        print("failed:", failed or "none")
        import json as _j
        for n, _ in FULL_RUNS:
            f = f"{ROOT}/final_full{SUFFIX}/{n}/result.json"
            if os.path.exists(f):
                print(f"{n}: public mean F1 {_j.load(open(f))['validation']['Average']['f1']:.4f} (thresholds tuned on public)")
        '''),
        md("## 4 · f9: time, compare, decide"),
        code('''
        run("f9_bench_compare", "f9", OLD_RUNS="", LEGACY={}, INCUMBENT="L4_pretrained_s0", MAKE_BUNDLE=False)
        print("decision:", f"{FINAL}{SUFFIX}/f9_decision.json")
        '''),
    ]
    write("colab_all.ipynb", cells)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for i, (run, over, why) in enumerate(RUNS + PRUNE_RUNS):
        train_notebook(run, over, why, prefix="f2_prune_" if over.get("INIT") == "prune" else "f1_train_")
    bench_notebook()
    colab_all_notebook()
