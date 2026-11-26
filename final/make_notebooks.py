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
    ("L4_pretrained_s0", dict(LAYERS=4, SEED=0),
     "The incumbent S3 labels-only, seed 0 (same recipe as the kd6 S3 student). Without the server's runs this "
     "rebuilds S3: it also trains the domain tokenizer, and the `_s3`/prune runs start from it, so run it FIRST."),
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
     "f512_h4 recovered with distillation from the unpruned S3 itself (teacher logits take ~1 min, no 5-hour pipeline). "
     "Caveat: S3 was trained on these rows, so its logits are in-sample and close to the labels; this tests "
     "*function matching* (keep the pruned model close to S3), not label smoothing. `_kd` below is the honest-target control."),
    ("L4_prune_f512_h4_kd_s0", dict(FFN=512, HEADS=4, KD=True, **PR),
     "f512_h4 recovered with the kd3 out-of-fold teacher-ensemble soft targets (teachers never saw the row): "
     "the control for the in-sample self-KD run."),
    # ---- improvement round (2026-11-26): better recovery for the winner (f512_h8, score 0.9541)
    ("L4_prune_f512_h8_e5_s0", {**PR, "FFN": 512, "HEADS": 8, "EPOCHS": 5, "TAG": "_e5"},
     "Winner recipe with 5 recovery epochs instead of 3: pruning + extra training beat full S3, so does more help?"),
    ("L4_prune_f512_h8_skd_s0", {**PR, "FFN": 512, "HEADS": 8, "SELF_KD": True},
     "Winner recipe recovered with distillation from the unpruned S3 (function matching; no 5-hour pipeline)."),
    ("L4_prune_f768_h8_s0", {**PR, "FFN": 768, "HEADS": 8},
     "Gentler prune: FFN 768 (vs 512) keeps more capacity for +~10% compute."),
    # deeper-but-narrow: depth is what vulnerability F1 needs (L2 lost 0.012, width pruning lost nothing)
    ("L6_prune_f512_h8_s0", {**PR, "FFN": 512, "HEADS": 8, "LAYERS": 6, "S3_FROM": "L6_pretrained_s0"},
     "All 6 CodeT5-small blocks (fine-tuned with the domain tokenizer), each pruned to FFN 512 / 8 heads: ~1.5x the "
     "winner's compute for the depth that vulnerability F1 needs."),
]
RUNS.append(("L6_pretrained_s0", dict(LAYERS=6, SEED=0),
             "All 6 CodeT5-small blocks + domain tokenizer, 5 epochs: the start point of the deeper-but-narrow prune."))
# full-data final model: the recipe of the best held-out run (chosen by colab_runner, env FULL_TWIN), trained on
# train + dev with the twin's thresholds
FULL_NB = ("full_best", dict(FULL=True, TWIN="L4_prune_f512_h8_s0"),
           "FINAL MODEL: the recipe of the best held-out run (TWIN, chosen by colab_runner) retrained on train + dev "
           "(+11% data). Keeps the last weights and the twin's dev thresholds; its dev scores are in-sample.")
# candidates for the full-data retrain (held-out runs of the improvement round + the current winner)
FULL_CANDIDATES = ["L4_prune_f512_h8_s0", "L4_prune_f512_h8_e5_s0", "L4_prune_f512_h8_skd_s0", "L4_prune_f768_h8_s0"]

# Every run uses ONE GPU (the college server rule: GPU 0 or GPU 1, never both). Change it here, or per
# launch with FORCE_GPU=<id> (run_parallel.sh passes it through).
DEFAULT_GPU = "0"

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


ENV_CELL = '''
import os, sys, time, json, gc, shutil, importlib.util, subprocess
SMOKE = SMOKE or os.environ.get("NB_SMOKE") == "1"   # colab_runner passes its SMOKE / COLAB_ROOT settings this way
COLAB_ROOT = os.environ.get("COLAB_ROOT_OVERRIDE") or COLAB_ROOT
ON_COLAB = ("google.colab" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG"))
            or os.environ.get("COLAB_RUNNER") == "1" or os.path.isdir("/content/sample_data"))
if ON_COLAB:
    # Google Colab: everything lives on Drive so a disconnect loses nothing (training resumes from
    # last.pt, f9 from its per-run cache). Layout: COLAB_ROOT/kd_runs (the server's earlier runs, read
    # only, optional) and COLAB_ROOT/final_runs (outputs). colab_runner mounts Drive before starting us.
    if not os.path.isdir(os.path.dirname(COLAB_ROOT)):
        from google.colab import drive
        drive.mount("/content/drive")
    RUNS_ROOT = os.path.join(COLAB_ROOT, "final_runs")
    OLD_RUNS = os.path.join(COLAB_ROOT, "kd_runs")
    for m in ["datasets"]:
        if importlib.util.find_spec(m) is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", m], check=True)
    print("Colab: Drive mounted, COLAB_ROOT =", COLAB_ROOT)
KD_ROOT = os.path.join(COLAB_ROOT, "kd") if ON_COLAB else (globals().get("OLD_RUNS") or "")   # kd_soft_targets_colab output
START = globals().get("START") or os.getcwd()      # re-running this cell must not nest folders
at = lambda p: p if (not p or os.path.isabs(p)) else os.path.join(START, p)
RUNS_ROOT = at(RUNS_ROOT) + ("_smoke" if SMOKE else "")
GPU = os.environ.get("FORCE_GPU") or GPU            # run_parallel.sh: FORCE_GPU=1 bash run_parallel.sh
assert "," not in str(GPU), "use one GPU per run (never both)"
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU)      # before torch touches CUDA
print("GPU    :", GPU)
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
             GPU="0", FFN=0, HEADS=0, SELF_KD=False, TAG="", S3_FROM="L4_pretrained_s0", FULL=False, TWIN="")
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
    KD         = {s["KD"]}          # True: distil from the kd3 teacher-ensemble soft targets (out-of-fold, as in kd6)
    SELF_KD    = {s["SELF_KD"]}          # prune only: distil from the unpruned S3 student itself. Its logits on
                                # these rows are IN-SAMPLE (S3 trained on them): function matching, not
                                # label smoothing. Compare with the KD=True prune run.
    SEED       = {s["SEED"]}
    TAG        = "{s["TAG"]}"          # appended to the run name, e.g. "_e5" for a recipe variant of the same config
    FULL       = {s["FULL"]}          # True: retrain the recipe of TWIN on train + dev (final model); keeps the last
    TWIN       = "{s["TWIN"]}"          #   weights and TWIN's dev thresholds. env FULL_TWIN overrides TWIN.
    EPOCHS, BS = {s["EPOCHS"]}, 32
    LR, HEAD_LR, EMB_LR = {s["LR"]}, {s["HEAD_LR"]}, {s["EMB_LR"]}   # encoder / head / embedding table
    MAX_LEN    = 512
    ALPHA, KD_T = (0.3, 0.1), 2.0   # KD only: weight of the hard loss per task, temperature

    GPU        = "{s["GPU"]}"          # ONE GPU id (never "0,1"); env FORCE_GPU overrides it
    RUNS_ROOT  = "final_runs"   # outputs go to RUNS_ROOT/<run name>/ (relative to where Jupyter started)
    OLD_RUNS   = "/scratch/user4/code_classification/kd_work/runs"   # earlier runs: READ ONLY
    S3_RUN     = "kd_student_S3_codet5s_L4_len512_domtok_labels_seed0"   # server S3 under OLD_RUNS, used if present
    S3_FROM    = "{s["S3_FROM"]}"   # otherwise S3 = this run of the sweep (RUNS_ROOT/<S3_FROM>/export); start point of s3/prune
    SOFT_TARGETS = "kd3_soft_targets/soft_targets.npz"                  # under OLD_RUNS or KD_ROOT; KD only
    HF_TOKEN   = ""   # "" = use $HF_TOKEN if set. Never commit it filled in.
    HF_HOME    = ""   # optional Hugging Face cache folder
    DATA_DIR   = ""   # optional load_from_disk() folder from preprocessing/preprocess.py ("" = download)
    SMOKE      = False   # True: a few-minute end-to-end check on 3,000 rows into RUNS_ROOT + "_smoke"
    COLAB_ROOT = "/content/drive/MyDrive/nlbse27"   # Google Colab only: RUNS_ROOT/OLD_RUNS become COLAB_ROOT/final_runs, /kd_runs
    '''
    cells = [
        md(f'''
        # {prefix.split("_")[0]} · {run}

        {why}

        One training run of the final sweep. Every `f1_train_*` notebook is independent, so several can
        run at the same time on ONE GPU (`GPU` setting, or `FORCE_GPU` env; never both GPUs). When they
        have all finished, run `f9_bench_compare` to time them and pick the configuration.

        * **Reads** (never writes) the earlier runs in `OLD_RUNS`: the domain tokenizer of the S3
          student, its weights when `INIT = "s3"`, and the kd3 soft targets when `KD = True`.
        * **Writes** only to `RUNS_ROOT/<run name>/`: `model.pt`, `best.json`, `result.json`,
          dev/validation probabilities, `train.log` (`tail -f` it) and `export/` (encoder,
          head, tokenizer, `model_config.json`).
        * **Resumes** from `last.pt` if the kernel dies: run all cells again. A finished run
          (`result.json` present) is not retrained.
        * No regex post-processing: the one model predicts both labels (on dev the regex OR added
          0.0000 MAT F1 to S3).

        Headless, so a closed SSH session doesn't kill it (inside `tmux`):

            jupyter nbconvert --to notebook --execute {prefix + run}.ipynb \\
                --output {prefix + run}.out.ipynb --ExecutePreprocessor.timeout=-1
        '''),
        md("## Settings"),
        code(settings),
        md("## Environment"),
        code(ENV_CELL),
        md("## Library\nGenerated from `final/flib.py` by `final/make_notebooks.py`; edit it there."),
        code(LIB),
        md("## Data and tokenizer"),
        code('''
        TWIN_THR = None
        if FULL:   # full-data run: the recipe of the TWIN run (best held-out run), trained on train + dev
            TWIN = os.environ.get("FULL_TWIN") or TWIN
            assert TWIN, "FULL = True needs TWIN (or env FULL_TWIN): the held-out run whose recipe to retrain"
            tw = json.load(open(os.path.join(RUNS_ROOT, TWIN, "result.json")))
            LAYERS, INIT, KD, SELF_KD, SEED = tw["layers"], tw["init"], tw["kd"], tw.get("self_kd", False), tw["seed"]
            FFN, HEADS = tw.get("d_ff", 0), tw.get("num_heads", 0)
            EPOCHS = tw["epochs"]; LR, HEAD_LR, EMB_LR = tw["lr"]
            S3_FROM = tw.get("s3_from", S3_FROM)
            TWIN_THR = json.load(open(os.path.join(RUNS_ROOT, TWIN, "best.json")))["thresholds"]
        CONFIG = (f"L{LAYERS}_prune_f{FFN}_h{HEADS}" if INIT == "prune" else f"L{LAYERS}_{INIT}") + \
                 ("_kd" if KD else "") + ("_skd" if SELF_KD else "") + TAG
        if FULL:
            CONFIG = tw["config"] + "_full"
        RUN = f"{TWIN}_full" if FULL else f"{CONFIG}_s{SEED}"
        OUT = os.path.join(RUNS_ROOT, RUN)
        guard_path(OUT, OLD_RUNS)
        os.makedirs(OUT, exist_ok=True)
        sys.stdout = Tee(os.path.join(OUT, "train.log"))
        print(f"== {RUN} ==  ({time.strftime('%Y-%m-%d %H:%M')})")
        device, amp = setup(SEED)

        # Where S3 (tokenizer + weights) comes from:
        #  * the server's earlier kd6 run in OLD_RUNS, if it is there (keeps the old runs comparable);
        #  * otherwise it is REBUILT here: the tokenizer is trained into RUNS_ROOT/_tokenizer (same recipe,
        #    train rows only) and S3 = the L4_pretrained_s0 run of this sweep (the same training recipe).
        S3_LEGACY = os.path.join(OLD_RUNS, S3_RUN)
        LEGACY = os.path.exists(os.path.join(S3_LEGACY, "tokenizer", "tokenizer.json"))
        S3_DIR = S3_LEGACY if LEGACY else os.path.join(RUNS_ROOT, S3_FROM, "export")
        tok_src = os.path.join(S3_LEGACY if LEGACY else RUNS_ROOT, "tokenizer" if LEGACY else "_tokenizer")
        ST_PATH = next((p for p in [os.path.join(OLD_RUNS, SOFT_TARGETS), os.path.join(KD_ROOT, SOFT_TARGETS)]
                        if os.path.exists(p)), os.path.join(KD_ROOT, SOFT_TARGETS))
        print("S3 source:", "server run " + S3_LEGACY if LEGACY else "rebuilt here (" + S3_DIR + ")")
        need = []
        if INIT in ("s3", "prune"):
            need += [os.path.join(S3_DIR, "encoder", "config.json"), os.path.join(S3_DIR, "head.pt")]
            if not LEGACY:
                need += [os.path.join(RUNS_ROOT, S3_FROM, "result.json")]
        if KD:
            need += [ST_PATH]
        missing = [p for p in need if not os.path.exists(p)]
        assert not missing, ("input files missing:\\n  " + "\\n  ".join(missing) +
                             f"\\n(INIT='{INIT}' needs the {S3_FROM} run to have finished first; KD needs the kd3 soft "
                             "targets: run kd_soft_targets_colab, or copy kd_work/runs/kd3_soft_targets into OLD_RUNS)")

        MAXLEN = 128 if SMOKE else MAX_LEN
        d = load_data(DATA_DIR, sample=3000 if SMOKE else 0, test_sample=1000 if SMOKE else 0)
        IDX_TR = np.concatenate([d["idx_tr"], d["idx_dev"]]) if FULL else d["idx_tr"]   # FULL: train on train + dev
        Xtr, Xdev = rows(d, IDX_TR), rows(d, d["idx_dev"])
        Ytr, Ydev = d["Y"][IDX_TR], d["Y"][d["idx_dev"]]
        if FULL:
            print(f"FULL: training on {len(IDX_TR)} rows (train + dev) with the recipe of {TWIN}; "
                  f"thresholds fixed to {TWIN_THR}; dev scores below are IN-SAMPLE")
        if os.path.exists(os.path.join(tok_src, "tokenizer.json")):
            tok = load_tok(tok_src)
        else:
            t = time.time()
            tok = train_domain_tokenizer(Xtr, tok_src, 2000 if SMOKE else 32000, 2, MAX_LEN)
            print(f"trained the domain tokenizer ({len(tok)} tokens) on the train rows in {time.time() - t:.0f}s -> {tok_src}")
        PAD = tok.pad_token_id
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
                P_ = sigmoid(Ztr)   # in-sample: expect most targets near 0/1 (see the SELF_KD caveat)
                print("self-KD targets with p<.05 or p>.95 (vuln, MAT):",
                      ((P_ < .05) | (P_ > .95)).mean(0).round(3))
            imp_path = os.path.join(OUT, "importance.pt")   # reused on resume, so the kept units don't change
            twin_imp = os.path.join(RUNS_ROOT, TWIN, "importance.pt") if FULL else ""
            if FULL and not os.path.exists(imp_path) and os.path.exists(twin_imp):
                shutil.copy(twin_imp, imp_path)                # FULL: prune exactly the twin's units
                print("pruning with the twin's importance scores:", twin_imp)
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
            st_path = ST_PATH
            st = np.load(st_path)
            full = dict(zip(st["idx"].tolist(), st["z"]))
            Ztr = np.array([full.get(i, (np.nan, np.nan)) for i in IDX_TR], np.float32)   # dev rows (FULL): hard loss only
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
                             max_steps=40 if SMOKE else 0, log_every=10 if SMOKE else 200,
                             select="last" if FULL else "best", fixed_thr=TWIN_THR)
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
        thr = list(TWIN_THR) if FULL else best_thresholds(Ydev, Pdev)   # FULL: dev was trained on
        S_te = pretokenize(tok, d["Xte"], MAXLEN)
        Pte = sigmoid(predict_logits(packed, S_te, PAD, device, amp, bs=600))
        res_dev, res_te = scores(Ydev, Pdev, thr), scores(d["Yte"], Pte, thr)
        fast = FastT5(model, MAXLEN).eval()         # fewer kernels per forward (f9 times it vs packed)
        eq = max(check_equivalence(model, w, S_te, PAD, device, max_len=MAXLEN) for w in (robust, packed, fast))
        print(f"thresholds {thr} | PaddingRobust/PackedT5 vs plain (fp32, padded to {MAXLEN}): max |dlogit| = {eq:.2e}")
        assert eq < 1e-3, "a wrapper changed the predictions"
        # the T4 runs fp16: check the wrappers there too (nan on CPU)
        eq_half = max(check_equivalence(model, w, S_te, PAD, device, max_len=MAXLEN, dtype=torch.float16)
                      for w in (robust, packed, fast))
        print(f"same check under fp16 autocast: max |dlogit| = {eq_half:.2e} (tolerance {HALF_TOL})")
        if eq_half > HALF_TOL:
            print("!! WARNING: a wrapper differs from the plain model under fp16; check before submitting")
        # the exported tokenizer must normalise whitespace itself (raw `Function` text in = same ids)
        from datasets import load_dataset
        raw_te = list(load_dataset(DATASET, split="test")["Function"])
        n_bad = check_tokenizer_normalizes(tok, raw_te)
        print(f"tokenizer on raw vs normalised text: {n_bad} differing rows of 2000")
        assert n_bad == 0, "the tokenizer does not reproduce normalize_ws()"
        ag = analytic_gflops(model, S_te, MAXLEN)
        print(f"analytic GFLOPs on the validation split (incl. attention): {ag['total']:,.0f} "
              f"(linear {ag['linear']:,.0f}, attention {ag['attention']:,.0f})")
        print("dev:"); print(score_table(res_dev))
        print("validation (public test split):"); print(score_table(res_te))

        best = json.load(open(os.path.join(OUT, "best.json")))
        cfg = dict(name=RUN, config=CONFIG, layers=LAYERS, init=INIT, kd=KD, self_kd=SELF_KD, seed=SEED, max_len=MAXLEN,
                   d_ff=model.encoder.config.d_ff, num_heads=model.encoder.config.num_heads,
                   thresholds=thr, normalize_whitespace=True, tokenizer_normalizes_whitespace=True,
                   chunk_tokens=robust.chunk_tokens,
                   max_rows=robust.max_rows, bin_width=robust.bin_width, s3_from=S3_FROM,
                   full=FULL, twin=TWIN if FULL else None, train_rows=len(IDX_TR))
        np.save(os.path.join(OUT, "dev_probs.npy"), Pdev.astype(np.float32))
        np.save(os.path.join(OUT, "dev_labels.npy"), Ydev)
        np.save(os.path.join(OUT, "val_probs.npy"), Pte.astype(np.float32))
        export_run(OUT, model, tok, cfg)
        if not DONE:
            save_json(dict(cfg, best_step=best["step"], epochs=EPOCHS, lr=[LR, HEAD_LR, EMB_LR], dev=res_dev,
                           validation=res_te, equivalence_max_abs_diff=eq, equivalence_fp16_max_abs_diff=eq_half,
                           analytic_gflops_validation=ag, train_minutes=train_min,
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
        On Google Colab use a **T4** runtime; Drive is mounted automatically, and if the runtime
        disconnects, *Run all* again: runs already timed are read from `RUNS_ROOT/f9_cache`.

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
        md("## Settings"),
        code('''
        RUNS_ROOT = "final_runs"   # where the f1 notebooks wrote (relative to where Jupyter started)
        OLD_RUNS  = "/scratch/user4/code_classification/kd_work/runs"   # READ ONLY; "" on Colab/Kaggle
        LEGACY    = {               # earlier students to include: run folder under OLD_RUNS -> (config, seed)
            "kd_student_S3_codet5s_L4_len512_domtok_labels_seed0": ("L4_pretrained", 0),
            "kd_student_S3_codet5s_L4_len512_domtok_kd_seed0": ("L4_pretrained_kd", 0),
        }
        # other exported models to re-time with the SAME protocol (RESULTS.md mixes protocols): folder -> (config, seed).
        # The 6-layer domain-tokenizer model (0.943, timed single-pass) is the export of
        # codet5-small-domain-tokenizer-train_kaggle.ipynb (encoder/, head.pt, tokenizer/, meta.json).
        EXTRA_EXPORTS = {
            # "/path/to/codet5_small_domaintok32k": ("L6_domtok_fullft", 0),
        }
        INCUMBENT = "L4_pretrained_s0"   # the reference every run is compared with (colab_runner sets the 22M L2_s3_s0)
        import os; INCUMBENT = os.environ.get("F9_INCUMBENT") or INCUMBENT
        # "<wrapper>:<mode>": wrapper = fast (FastT5: PackedT5 with fewer kernels), packed (PackedT5, no padding in
        # the linear layers) or robust (PaddingRobust)
        MODES     = ["fast:sorted600", "fast:max600"]   # add "packed:sorted600" etc. to compare (costs T4 time)
        SELECT_MODE = "fast:sorted600"   # inference used for the decision
        COMPARE_PACKED = True   # also time the incumbent with PackedT5 (sorted600): fast vs packed on the same model
        ONLY_RUNS = []          # run folder names to score/time ([] = every exported run); env F9_ONLY="a,b" overrides
        ONLY_RUNS = [r for r in os.environ.get("F9_ONLY", "").split(",") if r] or ONLY_RUNS
        REPS      = 10
        BENCH     = True     # False: F1 only (no timing)
        TIME_PLAIN = True    # also time the incumbent WITHOUT the wrapper, every input padded to 512 (batches of 64)
        T4_REF    = {"runtime_s": 25.8, "gflops": 115929.1}   # S3 KD on a Colab T4, dynamic64 (RESULTS.md)
        # Off a T4 the runtime in the score is an estimate. "measured": runtime measured here x T4_FACTOR
        # (keeps per-op/profiler overhead, which dominates T4 runtime; T4 was 2.0-2.4x the RTX PRO 6000 in
        # RESULTS.md). "gflops": T4_REF runtime scaled by GFLOPs (ignores overhead, so it flatters PackedT5).
        RUNTIME_ESTIMATE = "measured"
        T4_FACTOR = 2.2
        # Seed-noise rule: a configuration only replaces the incumbent's configuration if its score_dev is
        # higher by more than 0.6 x the dev-F1 seed std (the score value of one std of noise).
        NOISE_RULE = True
        DEFAULT_SEED_STD = 0.0018   # used while a configuration has < 2 seeds (std of L4 seeds 1/2 on dev)
        N_BOOT    = 1000
        MAKE_BUNDLE = True
        INCLUDE_SMOKE = False    # True: also pick up runs in RUNS_ROOT + "_smoke"

        GPU       = "0"
        HF_TOKEN  = ""
        HF_HOME   = ""
        DATA_DIR  = ""
        SMOKE     = False   # True: 1,000 validation rows, 2 reps (quick check of this notebook)
        COLAB_ROOT = "/content/drive/MyDrive/nlbse27"   # Google Colab only: RUNS_ROOT/OLD_RUNS become COLAB_ROOT/final_runs, /kd_runs
        RESUME    = True    # reuse per-run results cached in RUNS_ROOT/f9_cache (same GPU + settings), so a disconnect doesn't restart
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
        print("on a T4:", ON_T4, "| runtime used for the score:", "measured" if ON_T4 else f"estimated ({RUNTIME_ESTIMATE})")

        # legacy students -> RUNS_ROOT/_legacy/<config>_s<seed>/export (copies; originals are only read)
        if OLD_RUNS:
            for folder, (config, seed) in LEGACY.items():
                src = os.path.join(OLD_RUNS, folder)
                dst = os.path.join(RUNS_ROOT, "_legacy", f"{config}_s{seed}", "export")
                guard_path(dst, OLD_RUNS)
                if os.path.exists(os.path.join(dst, "model_config.json")) or not os.path.isdir(src):
                    continue
                if os.path.isdir(os.path.join(RUNS_ROOT, f"{config}_s{seed}")):   # rebuilt in this sweep: don't duplicate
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
        for src, (config, seed) in EXTRA_EXPORTS.items():   # meta.json exports (domain-tokenizer notebook)
            dst = os.path.join(RUNS_ROOT, "_extra", f"{config}_s{seed}", "export")
            if os.path.exists(os.path.join(dst, "model_config.json")):
                continue
            os.makedirs(dst, exist_ok=True)
            for f in ["encoder", "tokenizer"]:
                shutil.copytree(os.path.join(src, f), os.path.join(dst, f), dirs_exist_ok=True)
            shutil.copy(os.path.join(src, "head.pt"), dst)
            m = json.load(open(os.path.join(src, "meta.json")))
            n_l = json.load(open(os.path.join(src, "encoder", "config.json"))).get("num_layers")
            save_json(dict(name=f"{config}_s{seed}", config=config, layers=n_l, init="extra", kd=False, seed=seed,
                           max_len=m["max_len"], thresholds=m.get("thresholds"), normalize_whitespace=True,
                           extra_source=src), os.path.join(dst, "model_config.json"))
            print("copied extra export", src, "->", dst)

        roots = [RUNS_ROOT] + ([RUNS_ROOT + "_smoke"] if INCLUDE_SMOKE else [])
        RUNS = sorted({os.path.dirname(os.path.dirname(p)) for r in roots
                       for p in glob.glob(os.path.join(r, "**", "export", "model_config.json"), recursive=True)})
        if ONLY_RUNS:
            missing = [r for r in ONLY_RUNS if r not in {os.path.basename(p) for p in RUNS}]
            assert not missing, f"ONLY_RUNS not found (not exported yet?): {missing}"
            RUNS = [p for p in RUNS if os.path.basename(p) in ONLY_RUNS]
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
        rows_out, probs, val_probs = [], {}, {}
        cache_key = dict(modes=MODES if BENCH else [], reps=reps, bench=BENCH, time_plain=TIME_PLAIN, smoke=SMOKE,
                         gpu=hardware()["gpu"], incumbent=INCUMBENT, compare_packed=COMPARE_PACKED)
        # one cache folder per settings combination, so changing MODES never overwrites earlier timings
        CACHE = os.path.join(RUNS_ROOT, "f9_cache", hashlib.md5(json.dumps(cache_key, sort_keys=True).encode()).hexdigest()[:10])
        os.makedirs(CACHE, exist_ok=True)
        for path in RUNS:
            cfile = os.path.join(CACHE, os.path.relpath(path, RUNS_ROOT).replace(os.sep, "__"))
            if RESUME and all(os.path.exists(cfile + s) for s in (".json", "_dev.npy", "_val.npy")):
                c = json.load(open(cfile + ".json"))
                rows_out.append(c["row"]); probs[c["row"]["run"]] = (np.load(cfile + "_dev.npy"), c["row"]["thr"])
                val_probs[c["row"]["run"]] = np.load(cfile + "_val.npy")
                print(f"{c['row']['run']:24s} cached (f9_cache), dev {c['row']['dev_f1']:.4f}", flush=True)
                continue
            clf, tok, cfg = load_run(path, device)
            name, ml = cfg["name"], cfg["max_len"]
            S_dev, S_te = tokenised(tok, path, ml)
            robust = PaddingRobust(clf, ml).eval()
            wrap = {"robust": robust, "packed": PackedT5(clf, ml).eval(), "fast": FastT5(clf, ml).eval()}
            Pdev = sigmoid(predict_logits(wrap["fast"], S_dev, tok.pad_token_id, device, amp, bs=600))
            FULL_RUN = bool(cfg.get("full"))      # trained on train + dev: fixed thresholds of its twin, dev in-sample
            thr = list(cfg["thresholds"]) if FULL_RUN else best_thresholds(Ydev, Pdev)
            r_dev = scores(Ydev, Pdev, thr)
            eq = max(check_equivalence(clf, w, S_te, tok.pad_token_id, device, max_len=ml) for w in wrap.values())
            eq_half = max(check_equivalence(clf, w, S_te, tok.pad_token_id, device, max_len=ml, dtype=torch.float16)
                          for w in wrap.values())
            if eq_half > HALF_TOL:
                print(f"!! {name}: wrapper vs plain under fp16 differs by {eq_half:.3f} (> {HALF_TOL})")
            ag = analytic_gflops(clf, S_te, ml)
            row = dict(run=name, config=cfg["config"], seed=cfg["seed"], layers=cfg["layers"], full=FULL_RUN,
                       twin=cfg.get("twin"),
                       d_ff=clf.encoder.config.d_ff, heads=clf.encoder.config.num_heads,
                       params_m=sum(p.numel() for p in clf.parameters()) / 1e6, thr=thr, eq_max_diff=eq,
                       eq_fp16_max_diff=eq_half, analytic_gflops=ag["total"], analytic_attention_gflops=ag["attention"],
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
                if name == INCUMBENT and COMPARE_PACKED and "packed:sorted600" not in MODES:
                    _, rt, gf = benchmark(wrap["packed"], S_te, tok.pad_token_id, device, amp, "sorted600", reps, ml)
                    row["packed_ref_runtime"], row["packed_ref_gflops"] = rt, gf
            if Pte is None:
                Pte = sigmoid(predict_logits(wrap["fast"], S_te, tok.pad_token_id, device, amp, bs=600))
            r_te = scores(d["Yte"], Pte, thr)
            row.update(val_vuln=r_te["Vulnerability"]["f1"], val_mat=r_te["MAT"]["f1"], val_f1=r_te["Average"]["f1"])
            probs[name] = (Pdev, thr)
            val_probs[name] = Pte
            rows_out.append(row)
            np.save(cfile + "_val.npy", Pte.astype(np.float32))
            np.save(cfile + "_dev.npy", Pdev.astype(np.float32))      # resume point: this run is done
            save_json({"key": cache_key, "row": row}, cfile + ".json")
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
           "`rt_used` is the measured runtime on a T4. Off a T4 it is an estimate (`RUNTIME_ESTIMATE`): "
           "`measured` = runtime measured here × `T4_FACTOR`, or `gflops` = `T4_REF runtime × GFLOPs / "
           "T4_REF GFLOPs`; the decision is then marked provisional. `score_val` uses the validation F1 (public "
           "split), `score_dev` the dev F1. `x2` = the same with runtime and GFLOPs doubled (hidden set "
           "is 2× the public one, if the totals scale with it). `analytic_gflops` is a hand count incl. "
           "attention: compare it with the profiler number (the official metric) for the paper."),
        code('''
        def est_runtime(rt_measured, g):
            if ON_T4:
                return rt_measured
            if RUNTIME_ESTIMATE == "measured":
                return rt_measured * T4_FACTOR
            return T4_REF["runtime_s"] * g / T4_REF["gflops"]

        def add_scores(R, mode):
            g = R[f"{mode}_gflops"]
            rt = est_runtime(R[f"{mode}_runtime"], g)
            R[f"{mode}_rt_used"] = rt
            R[f"{mode}_profiler_share"] = g / R["analytic_gflops"]   # < 1: FLOPs the profiler does not see
            for split in ["dev", "val"]:
                R[f"{mode}_score_{split}"] = [composite(f, r, x) for f, r, x in zip(R[f"{split}_f1"], rt, g)]
                R[f"{mode}_score_{split}_x2"] = [composite(f, 2 * r, 2 * x) for f, r, x in zip(R[f"{split}_f1"], rt, g)]
        if BENCH:
            for m in MODES:
                add_scores(R, m)
        if BENCH and INCUMBENT in R.index and "max_plain_gflops" in R:
            g = R.loc[INCUMBENT, "max_plain_gflops"]
            rt = est_runtime(R.loc[INCUMBENT, "max_plain_runtime"], g)
            print(f"incumbent WITHOUT the wrapper, every input padded to 512: {g:,.0f} GFLOPs, runtime {rt:.1f}s -> "
                  f"score_val {composite(R.loc[INCUMBENT, 'val_f1'], rt, g):.4f}")
        if BENCH and INCUMBENT in R.index and "packed_ref_runtime" in R and f"{SELECT_MODE}_runtime" in R:
            pr, fr = R.loc[INCUMBENT, "packed_ref_runtime"], R.loc[INCUMBENT, f"{SELECT_MODE}_runtime"]
            print(f"incumbent, same model: PackedT5 {pr:.1f}s / {R.loc[INCUMBENT, 'packed_ref_gflops']:,.0f} GF  vs  "
                  f"{SELECT_MODE} {fr:.1f}s / {R.loc[INCUMBENT, SELECT_MODE + '_gflops']:,.0f} GF  ({100 * (fr / pr - 1):+.0f}% runtime)")
        cols = ["config", "seed", "layers", "dev_f1", "val_f1", "eq_fp16_max_diff", "analytic_gflops"] + (
               [c for m in MODES for c in (f"{m}_gflops", f"{m}_profiler_share", f"{m}_rt_used", f"{m}_score_val",
                                           f"{m}_score_val_x2")] if BENCH else [])
        pd.set_option("display.width", 250)
        print(R[cols].round(4).sort_values("dev_f1", ascending=False).to_string())
        '''),
        md("## Configurations: seeds, paired bootstrap on dev, decision"),
        code('''
        agg = {"dev_f1": ["mean", "std", "count"], "val_f1": ["mean", "std"]}
        if BENCH:
            agg.update({f"{SELECT_MODE}_gflops": "mean", f"{SELECT_MODE}_rt_used": "mean"})
        # full-data runs saw dev in training: they never take part in the dev-based choice (reported separately)
        R["full"] = R.get("full", pd.Series(False, index=R.index)).fillna(False).astype(bool)
        RH = R[~R["full"]]
        C = RH.groupby("config").agg(agg)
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
                if name != INCUMBENT and name in RH.index:
                    boot[name] = paired_bootstrap(Ydev, P, t, Pi, ti, n=2 if SMOKE else N_BOOT)
            R["dev_diff_vs_incumbent"] = [boot.get(n, {}).get("diff", 0.0) for n in R.index]
            R["p_not_better"] = [boot.get(n, {}).get("p_not_better", float("nan")) for n in R.index]
            print(R[["config", "dev_f1", "dev_diff_vs_incumbent", "p_not_better"]].round(4).to_string())

        key = "score_dev" if BENCH else "dev_f1_mean"
        C = C.sort_values(key, ascending=False)
        print(); print(C.round(4).to_string())
        BEST = C.index[0]
        INC_CONFIG = R.loc[INCUMBENT, "config"] if INCUMBENT in R.index else None
        CHOSEN, noise_note = BEST, ""
        if NOISE_RULE and INC_CONFIG in C.index and BEST != INC_CONFIG:
            # dev is used for checkpoints, thresholds and this choice, and the seeds of one config differ by
            # ~0.002 dev F1: a margin smaller than one seed std (in score units) is not evidence
            stds = C["dev_f1_std"].where(C["dev_f1_count"] >= 2)
            seed_std = float(np.nanmax([stds.get(BEST, np.nan), stds.get(INC_CONFIG, np.nan), DEFAULT_SEED_STD]))
            margin = C.loc[BEST, key] - C.loc[INC_CONFIG, key]
            noise = 0.6 * seed_std
            if margin <= noise:
                CHOSEN = INC_CONFIG
                noise_note = (f"{BEST} beats {INC_CONFIG} by {margin:+.4f} {key}, within seed noise ({noise:.4f}): "
                              f"keeping {INC_CONFIG}")
            else:
                noise_note = f"{BEST} beats {INC_CONFIG} by {margin:+.4f} {key} (> seed noise {noise:.4f})"
            print(noise_note)
        n_seeds = int(C.loc[CHOSEN, "dev_f1_count"])
        print(f"\\nchosen configuration (by {key}): {CHOSEN}  ({n_seeds} seed(s))")
        if n_seeds < 3:
            print(f"!! only {n_seeds} seed(s) for {CHOSEN}: open its f1 notebook, set SEED = 1 (then 2), run it, "
                  "then re-run this notebook before trusting the choice.")
        if not ON_T4:
            print(f"!! PROVISIONAL: not on a T4, runtime estimated ({RUNTIME_ESTIMATE}). Re-run on a T4 with t4_bundle.zip.")
        # the submission model: the full-data retrain of the chosen configuration's run, if there is one
        chosen_runs = list(RH.index[RH["config"] == CHOSEN])
        fulls = [n for n in R.index[R["full"]] if R.loc[n, "twin"] in chosen_runs]
        FINAL = fulls[0] if fulls else max(chosen_runs, key=lambda n: R.loc[n, "dev_f1"])
        fin = R.loc[FINAL]
        print(f"\\nSUBMISSION MODEL: {FINAL}" + (f" (full-data retrain of {fin['twin']})" if fin["full"] else ""))
        if BENCH:
            for m in MODES:
                print(f"  {m}: val F1 {fin['val_f1']:.4f} | {fin[m + '_rt_used']:.1f}s | {fin[m + '_gflops']:,.0f} GF | "
                      f"score {fin[m + '_score_val']:.4f} (hidden 2x {fin[m + '_score_val_x2']:.4f})")
            if INCUMBENT in R.index:
                ref = R.loc[INCUMBENT]
                print(f"  vs reference {INCUMBENT}: score {fin[SELECT_MODE + '_score_val'] - ref[SELECT_MODE + '_score_val']:+.4f}"
                      f" (val F1 {fin['val_f1'] - ref['val_f1']:+.4f})")
        decision = dict(chosen=CHOSEN, best_by_key=BEST, noise_rule=noise_note, key=key, on_t4=ON_T4,
                        provisional=not ON_T4, runtime_estimate=None if ON_T4 else RUNTIME_ESTIMATE,
                        select_mode=SELECT_MODE, final_model=FINAL, configs=C.reset_index().to_dict("records"),
                        runs=R.reset_index().to_dict("records"), bootstrap_vs_incumbent=boot)
        save_json(decision, os.path.join(RUNS_ROOT, "f9_decision.json"))
        print("saved", os.path.join(RUNS_ROOT, "f9_decision.json"))
        '''),
        md("## Error analysis (validation split) of the submission model and the reference\n"
           "Where are the errors? Vulnerability by project group (OSPR rows carry only the rule-based W label; "
           "Big-Vul/Devign add commit-based labels), SATD/MAT misses by comment visibility, errors by length."),
        code('''
        import re
        from datasets import load_dataset
        te = load_dataset(DATASET, split="test")
        if SMOKE:
            te = te.select(np.random.default_rng(1).choice(len(te), len(d["Yte"]), replace=False))
        proj = np.array(te["Projectname"])
        GROUP = {"Linux Kernel": "OSPR", "Chromium": "OSPR", "Mozilla Firefox": "OSPR", "qemu": "Devign", "FFmpeg": "Devign"}
        grp = np.array([GROUP.get(p, "Big-Vul") for p in proj])
        CMT = re.compile(r"//[^\\n]*|/\\*.*?\\*/", re.S); TAG = re.compile(r"\\b(todo|fixme|xxx|hack)\\b", re.I)
        Xte = d["Xte"]
        has_c = np.array([bool(CMT.search(x)) for x in Xte])
        has_tag = np.array([bool(TAG.search(" ".join(CMT.findall(x)))) for x in Xte])
        nchar = np.array([len(x) for x in Xte])
        Y = d["Yte"]
        report = {}
        for name in [FINAL] + ([INCUMBENT] if INCUMBENT in val_probs and INCUMBENT != FINAL else []):
            P, thr_ = val_probs[name], R.loc[name, "thr"]
            pred = np.stack([P[:, j] >= thr_[j] for j in range(2)], 1)
            rep = {"vuln_by_group": {}, "mat": {}, "vuln_by_length_quartile": {}}
            for g in ["OSPR", "Big-Vul", "Devign"]:
                m = grp == g
                yv, pv = Y[m, 0] == 1, pred[m, 0]
                tp, fp, fn = int((yv & pv).sum()), int((~yv & pv).sum()), int((yv & ~pv).sum())
                rep["vuln_by_group"][g] = dict(n=int(m.sum()), pos=int(yv.sum()), tp=tp, fp=fp, fn=fn,
                                                f1=2 * tp / max(2 * tp + fp + fn, 1), share_of_all_errors=None)
            tot = sum(v["fp"] + v["fn"] for v in rep["vuln_by_group"].values())
            for v in rep["vuln_by_group"].values():
                v["share_of_all_errors"] = (v["fp"] + v["fn"]) / max(tot, 1)
            ym, pm = Y[:, 1] == 1, pred[:, 1]
            miss = ym & ~pm
            rep["mat"] = dict(pos=int(ym.sum()), missed=int(miss.sum()), false_pos=int((~ym & pm).sum()),
                              missed_no_comment=int((miss & ~has_c).sum()),
                              missed_comment_no_tag=int((miss & has_c & ~has_tag).sum()),
                              missed_with_tag=int((miss & has_tag).sum()),
                              tag_rule_recall=float((ym & has_tag).sum() / max(ym.sum(), 1)))
            q = np.quantile(nchar, [0.25, 0.5, 0.75])
            bucket = np.digitize(nchar, q)
            for b in range(4):
                m = bucket == b
                yv, pv = Y[m, 0] == 1, pred[m, 0]
                tp, fp, fn = int((yv & pv).sum()), int((~yv & pv).sum()), int((yv & ~pv).sum())
                rep["vuln_by_length_quartile"][f"Q{b + 1}"] = dict(n=int(m.sum()), f1=2 * tp / max(2 * tp + fp + fn, 1),
                                                                   errors=fp + fn)
            report[name] = rep
            print(f"\\n== {name}")
            print(pd.DataFrame(rep["vuln_by_group"]).T.round(4).to_string())
            print("MAT:", rep["mat"])
            print("vuln by length quartile:", {k: (v["n"], round(v["f1"], 4)) for k, v in rep["vuln_by_length_quartile"].items()})
            for ex in np.where(miss & has_c & ~has_tag)[0][:8]:     # what do missed SATD comments look like?
                print("   missed SATD comment:", repr(" ".join(CMT.findall(Xte[ex]))[:140]))
        save_json(report, os.path.join(RUNS_ROOT, "f9_error_analysis.json"))
        print("saved", os.path.join(RUNS_ROOT, "f9_error_analysis.json"))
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


RUNNER_SETTINGS = '''
# SETTINGS
# PLAN "free": free Colab (one T4, short sessions, daily GPU quota): only what is needed to beat the
#   22M model (L2 from S3), in priority order, one run at a time (~8 T4-hours over a few days).
# PLAN "full": the whole sweep (Colab Pro / A100).
PLAN       = "improve"            # "free" | "full" | a name in PLANS below
FREE_PLAN  = ["f1_train_L4_pretrained_s0",        # rebuilds tokenizer + S3 (everything needs it)
              "f1_train_L2_s3_s0",                # the 22M model to beat (2 blocks from S3)
              "f2_prune_L4_prune_f512_h8_s0",     # same compute as the 22M model (50%), all 4 blocks kept
              "f2_prune_L4_prune_f512_h4_s0",     # 33% of the compute: cheaper than the 22M model
              "f1_train_L2_pretrained_s0",        # the other 22M variant, for the paper table
              "f9_bench_compare"]                 # official-style T4 timing + choice vs the 22M model
PLANS = {   # named queues (in order); PLAN picks one
    # improvement round, ordered so a finished final solution exists as early as possible
    "improve": ["f2_prune_L4_prune_f512_h8_e5_s0",    # #4 winner + 5 recovery epochs          (~40 min T4)
                "f2_prune_L4_prune_f512_h8_skd_s0",   # #4 winner + self-distillation from S3  (~30 min)
                "f2_prune_L4_prune_f768_h8_s0",       # #4 gentler prune (FFN 768)             (~30 min)
                "f3_full_best",                       # #3 best recipe retrained on train+dev  (~30-40 min)
                "f9_bench_compare",                   # #2/#1 final timing (FastT5) + error analysis (~1 h)
                "f1_train_L6_pretrained_s0",          # #5 6 blocks, 5 epochs                  (~70 min)
                "f2_prune_L6_prune_f512_h8_s0",       # #5 deeper-narrow prune                 (~35 min)
                "f9_bench_compare@2"],                # times the #5 model (rest from cache)   (~15 min)
}
if PLAN in PLANS:
    FREE_PLAN, PLAN = PLANS[PLAN], "free"
REFERENCE  = "L2_s3_s0"           # f9 compares every run against this one (the 22M model)
COLAB_ROOT = "/content/drive/MyDrive/nlbse27"   # outputs: COLAB_ROOT/final_runs (+ /kd for the teacher pipeline)
BUNDLE     = "colab_bundle_v3.zip"   # in COLAB_ROOT: every notebook of the sweep (made by final/make_notebooks.py)
BUILD_SOFT_TARGETS = False        # True: also run the teacher pipeline (~3-4 h on an A100, ~6 h on an L4) for the
                                  # 2 KD control runs. KD gave at most +0.002 F1 before, so it is off by default.
MAX_PARALLEL = 0                  # runs sharing the GPU; 0 = by GPU: A100/H100 3, L4 2, T4 and others 1
SKIP       = ["f1_train_L6_pretrained_s0", "f2_prune_L6_prune_f512_h8_s0", "f9_bench_compare@2"]
                                  # left out: the L6 extras (~2 h of free GPU quota); set SKIP = [] to run them
RETRIES    = 1                    # re-run a failed notebook once (e.g. out of memory while sharing the GPU)
SMOKE      = False                # True: every run on 3,000 rows into final_runs_smoke (~10 min total)
'''

RUNNER_ENV = '''
import os, sys, time, json, shutil, zipfile, subprocess, collections
if not os.path.isdir(os.path.dirname(COLAB_ROOT)):          # e.g. /content/drive/MyDrive
    from google.colab import drive
    drive.mount("/content/drive")
assert os.path.isdir(COLAB_ROOT), f"{COLAB_ROOT} not found in Drive: create it and upload {BUNDLE} there"
NB_DIR = os.path.join(COLAB_ROOT, "notebooks")
zp = os.path.join(COLAB_ROOT, BUNDLE)
stamp = os.path.join(NB_DIR, ".bundle_mtime")
if os.path.exists(zp) and (not os.path.exists(stamp) or open(stamp).read() != str(os.path.getmtime(zp))):
    with zipfile.ZipFile(zp) as z:
        z.extractall(NB_DIR)
    open(stamp, "w").write(str(os.path.getmtime(zp)))
    print("unpacked", BUNDLE, "->", NB_DIR)
assert os.path.isdir(NB_DIR), f"no notebooks: upload {BUNDLE} to {COLAB_ROOT}"
RUNS_ROOT = os.path.join(COLAB_ROOT, "final_runs" + ("_smoke" if SMOKE else ""))
KD_ROOT = os.path.join(COLAB_ROOT, "kd")
LOGS = os.path.join(RUNS_ROOT, "_executed")
os.makedirs(LOGS, exist_ok=True)
import torch
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
ON_T4 = "T4" in GPU_NAME
par = MAX_PARALLEL or (3 if any(g in GPU_NAME for g in ["A100", "H100"]) else 2 if "L4" in GPU_NAME else 1)
print(f"GPU: {GPU_NAME} | runs at once: {par} | outputs: {RUNS_ROOT}")
assert GPU_NAME != "none", "no GPU: Runtime -> Change runtime type -> a GPU"
'''

RUNNER_LOOP = '''
from IPython.display import clear_output
tok_ready = lambda: os.path.exists(os.path.join(RUNS_ROOT, "_tokenizer", "tokenizer.json"))
run_done = lambda run: os.path.exists(os.path.join(RUNS_ROOT, run, "result.json"))
soft_done = lambda: os.path.exists(os.path.join(KD_ROOT, "kd3_soft_targets", "soft_targets.npz"))
TRAIN = [n for n in JOBS if n.startswith(("f1_", "f2_", "f3_"))]
base_nb = lambda nb: nb.split("@")[0]               # "f9_bench_compare@2" runs the same notebook again

def proxy_score(run):
    """Dev-based score estimate used to pick the recipe for the full-data retrain (no timing needed):
    analytic GFLOPs, runtime scaled from the measured winner (23.9 s at 66,920 GFLOPs on the T4)."""
    r = json.load(open(os.path.join(RUNS_ROOT, run, "result.json")))
    g = r["analytic_gflops_validation"]["total"]
    return composite(r["dev"]["Average"]["f1"], 23.9 * g / 66920, g)

def composite(f1, rt, g):
    return 0.6 * f1 + 0.2 * max((1000 - rt) / 1000, 0) + 0.2 * max((3e6 - g) / 3e6, 0)

def best_twin():
    """Recipe for the full-data retrain: the best proxy score, but the incumbent winner (first candidate) is kept
    unless another run beats it by more than seed noise (same rule as f9: 0.6 x seed std of dev F1, in score units)."""
    c = [r for r in FULL_CANDIDATES if run_done(r)]
    if not c:
        return None
    best, inc = max(c, key=proxy_score), FULL_CANDIDATES[0]
    if inc in c and proxy_score(best) - proxy_score(inc) <= 0.6 * 0.6 * 0.0018:
        return inc
    return best

def run_name(nb):
    nb = base_nb(nb)
    if nb == "f3_full_best":
        t = best_twin()
        return f"{t}_full" if t else "(full: best recipe not known yet)"
    return nb.split("_", 2)[2]                     # f1_train_L3_pretrained_s0 -> L3_pretrained_s0

def f9_only(nb):
    """What this f9 entry scores/times: the reference (22M), the previous winner, the chosen recipe and its
    full-data retrain, plus deeper-narrow runs finished before this entry. Earlier timings come from the cache."""
    t = best_twin()
    names = [REFERENCE, "L4_prune_f512_h8_s0"] + ([t, f"{t}_full"] if t else [])
    names += [run_name(n) for n in queue[:queue.index(nb)] if n.startswith("f2_prune_L6")]
    return [n for n in dict.fromkeys(names) if run_done(n)]

def f9_done(nb):
    p = os.path.join(RUNS_ROOT, "f9_decision.json")
    if not os.path.exists(p):
        return False
    dec = json.load(open(p))
    return bool(dec.get("on_t4")) and set(f9_only(nb)) <= {r["run"] for r in dec.get("runs", [])}

def is_done(nb):
    if nb == "kd_soft_targets_colab":
        return soft_done()
    if base_nb(nb) == "f9_bench_compare":
        return f9_done(nb)
    return run_done(run_name(nb))

def before_done(nb, which):
    """entries of `which` queued before nb that are neither done nor failed"""
    return [n for n in queue[:queue.index(nb)] if n in which and not is_done(n) and n not in failed]

def ready(nb):
    """(can start now, reason if not)"""
    need = JOBS[base_nb(nb)]
    if base_nb(nb) == "f3_full_best":
        left = before_done(nb, TRAIN)
        if left:
            return False, f"waits for {len(left)} candidate run(s)"
        if not best_twin():
            return False, "no finished candidate recipe"
    if "tokenizer" in need and not tok_ready():
        return False, "waits for the tokenizer (L4_pretrained_s0)"
    if "s3" in need and not run_done("L4_pretrained_s0"):
        return False, "waits for L4_pretrained_s0 (= S3)"
    for dep in [x[4:] for x in need if x.startswith("run:")]:
        if not run_done(dep):
            return False, f"waits for {dep}"
    if "soft_targets" in need and not soft_done():
        return False, "waits for the teacher soft targets (kd_soft_targets_colab)"
    if "all_training" in need:
        left = before_done(nb, TRAIN)
        if left:
            return False, f"waits for {len(left)} training run(s)"
        if not ON_T4:
            return False, "needs a T4 runtime (switch runtime type to T4, then Run all again)"
    return True, ""

def last_line(nb):
    p = (os.path.join(RUNS_ROOT, run_name(nb), "train.log") if nb in TRAIN
         else os.path.join(RUNS_ROOT, "f9.log") if base_nb(nb) == "f9_bench_compare"
         else os.path.join(LOGS, nb + ".log"))
    try:
        with open(p, "rb") as f:
            f.seek(max(0, os.path.getsize(p) - 4000))
            lines = [l for l in f.read().decode("utf-8", "replace").splitlines() if l.strip()]
        return lines[-1][:150] if lines else ""
    except OSError:
        return ""

def start(nb):
    import tempfile                                     # local working dir (stage code, temp files)
    job_dir = os.path.join("/content/jobs" if os.path.isdir("/content") else os.path.join(tempfile.gettempdir(), "nlbse27_jobs"), nb)
    os.makedirs(job_dir, exist_ok=True)
    src = base_nb(nb)
    shutil.copy(os.path.join(NB_DIR, src + ".ipynb"), job_dir)
    env = dict(os.environ, COLAB_RUNNER="1", FORCE_GPU="0", NB_SMOKE="1" if SMOKE else "0", PYTHONUNBUFFERED="1",
               F9_INCUMBENT=REFERENCE, COLAB_ROOT_OVERRIDE=COLAB_ROOT)
    if src == "f3_full_best":
        env["FULL_TWIN"] = best_twin()
    if src == "f9_bench_compare":
        env["F9_ONLY"] = ",".join(f9_only(nb))
    log = open(os.path.join(LOGS, nb + ".log"), "a")
    log.write(f"\\n===== {time.ctime()} start on {GPU_NAME} {env.get('FULL_TWIN', '')}{env.get('F9_ONLY', '')}\\n"); log.flush()
    p = subprocess.Popen(["jupyter", "nbconvert", "--to", "notebook", "--execute", src + ".ipynb",
                          "--output", nb.replace("@", "_") + ".out", "--output-dir", LOGS, "--ExecutePreprocessor.timeout=-1",
                          "--ExecutePreprocessor.kernel_name=python3"],
                         cwd=job_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
    return p, log

KD_ON = BUILD_SOFT_TARGETS and not SMOKE and PLAN != "free"
if PLAN == "free":
    par = 1                                          # free tier: one run at a time, no parallel load
queue = [n for n in (FREE_PLAN if PLAN == "free" else JOBS) if n not in SKIP
         and not (n == "kd_soft_targets_colab" and not KD_ON)
         and not ("soft_targets" in JOBS[base_nb(n)] and not KD_ON and not soft_done())]
print("queue:", len(queue), "notebooks" + ("" if KD_ON or soft_done() else " (KD runs left out: BUILD_SOFT_TARGETS=False)"))
running, failed, tries, t0 = {}, {}, collections.Counter(), time.time()
while True:
    for nb, (p, log) in list(running.items()):          # collect finished jobs
        if p.poll() is not None:
            log.close(); del running[nb]
            if not is_done(nb):
                tries[nb] += 1
                if tries[nb] > RETRIES:
                    failed[nb] = f"exit code {p.returncode}: see {os.path.join(LOGS, nb + '.log')} and {nb}.out.ipynb"
    pending = [n for n in queue if n not in running and n not in failed and not is_done(n)]
    for nb in pending:                                   # start what can start
        if len(running) >= par:
            break
        ok, _ = ready(nb)
        if ok:
            running[nb] = start(nb)
    clear_output(wait=True)
    el = (time.time() - t0) / 60
    print(f"{time.strftime('%H:%M')} | {GPU_NAME} | {par} at once | elapsed {el:.0f} min | outputs {RUNS_ROOT}\\n")
    for nb in queue:
        state = ("DONE" if is_done(nb) else "RUNNING" if nb in running else "FAILED" if nb in failed
                 else "waiting")
        info = (last_line(nb) if nb in running else failed.get(nb, "") if nb in failed
                else ready(nb)[1] if state == "waiting" else "")
        print(f"{state:8s} {nb:42s} {info}")
    blocked = [n for n in pending if n not in running and not ready(n)[0]]
    if not running and (not pending or len(blocked) == len([n for n in pending if n not in running])):
        break
    time.sleep(60)
print("\\nfinished." if not failed else f"\\n{len(failed)} failed: fix and Run all again (finished runs are skipped).")
if not ON_T4 and not f9_done("f9_bench_compare"):
    print("Next: Runtime -> Change runtime type -> T4 GPU, then Run all: this notebook then runs f9 (the timing).")
'''


def runner_notebook():
    """colab_runner.ipynb: the whole sweep in ONE Colab session (Drive mounted once), headless, in
    dependency order, several at a time on a big GPU, resumable; on a T4 it also runs f9."""
    jobs = {}
    for run, over, _ in RUNS + PRUNE_RUNS:
        prefix = "f2_prune_" if over.get("INIT") == "prune" else "f1_train_"
        need = [] if run == "L4_pretrained_s0" else ["tokenizer"]   # s0 trains the tokenizer itself
        if over.get("INIT") in ("s3", "prune"):
            need.append("run:" + over.get("S3_FROM", "L4_pretrained_s0"))
        if over.get("KD"):
            need.append("soft_targets")
        jobs[prefix + run] = need
    jobs = {"kd_soft_targets_colab": [], **jobs, "f3_full_best": ["tokenizer"], "f9_bench_compare": ["all_training"]}
    cells = [
        md('''
        # colab_runner · the whole final sweep in one Colab session

        **How to use:** Runtime → Change runtime type → **A100** (or L4) GPU → *Run all*. Allow the Drive
        access prompt once. The last cell keeps running and refreshes a status table every minute; keep
        this tab open.

        * Trains every `f1_train_*` / `f2_prune_*` notebook headless, in dependency order, several at a
          time on a big GPU. Outputs and logs go to Drive (`COLAB_ROOT/final_runs`, executed notebooks and
          logs in `final_runs/_executed`).
        * Without the server's earlier runs, `f1_train_L4_pretrained_s0` rebuilds S3: it trains the domain
          tokenizer (everything else waits for it, ~5 min) and its model is the start point of the `_s3`
          and `f2_prune_*` runs (they wait for it, ~40 min on an A100).
        * **Disconnected?** Reconnect and *Run all* again: finished runs are skipped, running ones resume
          from their last checkpoint.
        * **When all training is done:** change the runtime type to **T4** and *Run all* again. This
          notebook then runs `f9_bench_compare` (official-style timing; T4 = the competition hardware),
          also resumable.
        * `BUILD_SOFT_TARGETS = True` adds the teacher pipeline and the two KD control runs.
        '''),
        md("## Settings"),
        code(RUNNER_SETTINGS),
        code("JOBS = " + json.dumps(jobs, indent=1) + "   # notebook -> what it waits for\n"
             "FULL_CANDIDATES = " + json.dumps(FULL_CANDIDATES) + "   # held-out runs whose best recipe gets the full-data retrain"),
        md("## Drive, notebooks, GPU"),
        code(RUNNER_ENV),
        md("## Run (status refreshes every minute)"),
        code(RUNNER_LOOP),
    ]
    write("colab_runner.ipynb", cells)


SUBMISSION_LOOP = '''
# ---- the organisers' evaluation loop (CodeBERT_baseline.ipynb), unchanged except for the model/tokenizer ----
repetitions = 10
total_flops = 0
total_time = 0
scores = []
test = ds["test"]
model.eval()
test_data = test.to_pandas()
batch_size = 600
# raw `Function` text in: whitespace normalisation happens INSIDE our tokenizer
tokenized_data = tokenizer(test_data["Function"].tolist(), return_tensors="pt", padding=True, truncation=True,
                           max_length=512)
dataset = TensorDataset(tokenized_data["input_ids"], tokenized_data["attention_mask"])
data_loader = DataLoader(dataset, batch_size=batch_size)
predictions = []
pbar = tqdm(total=len(test_data), desc="Predicting...")
for batch in data_loader:
    input_ids, attention_mask = batch
    input_ids = input_ids.to(device, non_blocking=True)
    attention_mask = attention_mask.to(device, non_blocking=True)
    begin = time.time()
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            with torch.profiler.profile(with_flops=True) as p:
                for _ in range(repetitions):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    total = time.time() - begin
    total_time = total_time + total
    total_flops = total_flops + (sum(k.flops for k in p.key_averages()) / 1e9)
    logits = outputs.logits
    probs = torch.sigmoid(logits)
    threshold = 0.5
    batch_predictions = (probs > threshold).int().cpu().numpy().tolist()
    predictions.extend(batch_predictions)
    del input_ids, attention_mask, outputs, logits, probs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    pbar.update(len(batch_predictions))
pbar.close()
labels = np.array(test_data["Label"].tolist())
labels_name = ["Vulnerability", "MAT"]
predictions = np.array(predictions)
for class_idx in range(len(labels_name)):
    tp = np.sum((predictions[:, class_idx] == 1) & (labels[:, class_idx] == 1))
    fp = np.sum((predictions[:, class_idx] == 1) & (labels[:, class_idx] == 0))
    fn = np.sum((predictions[:, class_idx] == 0) & (labels[:, class_idx] == 1))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    scores.append({"cat": labels_name[class_idx], "precision": precision, "recall": recall, "f1": f1})
print("----------------RESULTS--------------------")
print("Compute in GFLOPs:", total_flops / repetitions)
print("Avg runtime in seconds:", total_time / repetitions)
scores = pd.DataFrame(scores)
display(scores) if "display" in globals() else print(scores)
max_avg_runtime, max_avg_flops = 1000, 3000000
def score(avg_f1, avg_runtime, avg_flops):
    return (0.6 * avg_f1 + 0.2 * max((max_avg_runtime - avg_runtime) / max_avg_runtime, 0)
            + 0.2 * max((max_avg_flops - avg_flops) / max_avg_flops, 0))
avg_f1 = scores.f1.mean()
print("mean F1:", round(avg_f1, 4), "| submission score:", round(score(avg_f1, total_time / repetitions, total_flops / repetitions), 4))
'''


def submission_notebook():
    """submission.ipynb: the final model in the organisers' exact evaluation loop (for the paper and the
    organisers). Not part of colab_runner's queue."""
    cells = [
        md('''
        # NLBSE'27 code classification · submission model in the official evaluation loop

        **One multitask model:** `Function` text → CodeT5-small encoder (4 blocks, width-pruned, domain
        tokenizer with built-in whitespace normalisation) → masked mean pooling → MLP → 2 logits
        `[vulnerability, SATD]`. One forward pass gives both predictions.

        This notebook runs the **organisers' loop unchanged** (`CodeBERT_baseline.ipynb`: the whole test set
        tokenised with `padding=True`, batches of 600 in input order, profiler + 10 repetitions inside the
        timed region, sigmoid > 0.5). Only the tokenizer and model are ours:
        * the tokenizer normalises whitespace itself, so the raw `Function` column goes in;
        * `SubmissionModel` returns an object with `.logits`, like a Hugging Face classifier; inside, the
          padding-robust inference (`FastT5`) makes the cost independent of the padding to 512, and the
          per-task thresholds tuned on our dev split are folded into the logits
          (`logit - log(t / (1 - t))`), so `sigmoid > 0.5` reproduces them exactly.

        Run on a Colab **T4** (Runtime → Change runtime type → T4 GPU) for leaderboard-comparable numbers.
        '''),
        code("!pip install -q datasets"),
        md("## Settings"),
        code('''
        FINAL_RUN  = "L4_prune_f512_h8_s0"   # the final model (val F1 0.9390, T4 score 0.9541); "" = f9's choice
        MODEL_DIR  = ""   # folder with encoder/, head.pt, tokenizer/, model_config.json ("" = RUNS_ROOT/FINAL_RUN/export)
        COLAB_ROOT = "/content/drive/MyDrive/nlbse27"
        INFERENCE  = "packed" # packed (PackedT5: the path timed on the T4, score 0.9541) | fast (FastT5: same logits,
                              # fewer kernels, not yet timed on a T4) | plain (no wrapper)
        SMOKE      = False
        GPU, HF_TOKEN, HF_HOME, DATA_DIR = "0", "", "", ""
        RUNS_ROOT, OLD_RUNS = "final_runs", ""
        '''),
        md("## Environment"),
        code(ENV_CELL),
        md("## Library\nGenerated from `final/flib.py` by `final/make_notebooks.py`; edit it there."),
        code(LIB),
        md("## The model"),
        code('''
        import time, numpy as np, pandas as pd, torch, torch.nn as nn
        from tqdm import tqdm
        from torch.utils.data import DataLoader, TensorDataset
        from datasets import load_dataset
        from transformers.modeling_outputs import SequenceClassifierOutput
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
        if not MODEL_DIR:
            run = FINAL_RUN or json.load(open(os.path.join(RUNS_ROOT, "f9_decision.json")))["final_model"]
            MODEL_DIR = os.path.join(RUNS_ROOT, run, "export")
        print("model:", MODEL_DIR)

        class SubmissionModel(nn.Module):
            """Function text (token ids) -> SequenceClassifierOutput(logits [B, 2]) for [vulnerability, SATD];
            the dev-tuned thresholds are folded into the logits so that sigmoid > 0.5 applies them."""
            def __init__(self, export_dir, inference="fast"):
                super().__init__()
                clf, self.tokenizer, self.cfg = load_run(export_dir, device)
                self.net = clf if inference == "plain" else make_wrapper(inference, clf, self.cfg["max_len"])
                t = torch.tensor(self.cfg["thresholds"], dtype=torch.float32)
                self.register_buffer("shift", torch.log(t / (1 - t)))
            def forward(self, input_ids, attention_mask):
                z = self.net(input_ids, attention_mask)
                return SequenceClassifierOutput(logits=z - self.shift.to(device=z.device, dtype=z.dtype))

        model = SubmissionModel(MODEL_DIR, INFERENCE).to(device)
        tokenizer = model.tokenizer
        print("thresholds", model.cfg["thresholds"], "| params", sum(p.numel() for p in model.parameters()) / 1e6, "M")
        ds = load_dataset(DATASET)
        if SMOKE:
            ds["test"] = ds["test"].select(range(1200))
        '''),
        md("## Official evaluation loop"),
        code(SUBMISSION_LOOP),
    ]
    write("submission.ipynb", cells)


def bundle():
    """final/colab_bundle_v3.zip: every notebook colab_runner needs (upload it to COLAB_ROOT in Drive)."""
    import zipfile
    zp = os.path.join(HERE, "colab_bundle_v3.zip")
    kd_nb = os.path.join(os.path.dirname(HERE), "notebooks", "kd_soft_targets_colab.ipynb")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(OUT)):
            if f.endswith(".ipynb") and f != "colab_runner.ipynb" and not f.endswith(".out.ipynb"):
                z.write(os.path.join(OUT, f), f)
        if os.path.exists(kd_nb):
            z.write(kd_nb, "kd_soft_targets_colab.ipynb")
        else:
            print("!! notebooks/kd_soft_targets_colab.ipynb missing: run python distill/make_notebooks.py first")
    print("wrote", os.path.relpath(zp, os.path.dirname(HERE)))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for run, over, why in RUNS + PRUNE_RUNS:
        train_notebook(run, {"GPU": DEFAULT_GPU, **over}, why, prefix="f2_prune_" if over.get("INIT") == "prune" else "f1_train_")
    train_notebook(FULL_NB[0], {"GPU": DEFAULT_GPU, **FULL_NB[1]}, FULL_NB[2], prefix="f3_")
    bench_notebook()
    runner_notebook()
    submission_notebook()
    bundle()
