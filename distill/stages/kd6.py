"""kd6: generated from the kd6 notebook by distill/make_notebooks.py. Do not edit.
Run by kd_all; settings can be overridden with KD_SETTINGS="{...}"."""

# SETTINGS
MODEL_ID  = "Salesforce/codet5-small"
INIT_CKPT = ""        # optional: fine-tuned codet5_small_len512/model.pt ("" = pretrained weights)
LAYERS    = 4
DOMAIN_TOK = True
NEW_VOCAB, MIN_FREQ = 32000, 2
MAX_LEN   = 512       # S4: 256
VARIANTS  = ["labels", "kd"]
ALPHA     = (0.3, 0.1)
KD_T      = 2.0
SOFT_TARGETS = ""     # "" = find soft_targets.npz (kd3 output)
EPOCHS, BS, MICRO_BS = 5, 32, 32
LR, EMB_LR, HEAD_LR = 1e-4, 5e-4, 1e-3
EVALS_PER_EPOCH = 4
BENCH_BS, REPS = 64, 10
SEED      = 0
SKIP_DONE = True      # skip variants that already have a student_result.json
SAMPLE, TEST_SAMPLE, MAX_STEPS = 0, 0, 0   # smoke tests only

import os, ast as _ast
for _k, _v in _ast.literal_eval(os.environ.get("KD_SETTINGS") or "{}").items():
    assert _k in globals(), f"unknown setting {_k!r}"
    globals()[_k] = _v
    print(f"setting {_k} = {_v!r}")

import os
os.makedirs('distill', exist_ok=True)

import sys, json, time, gc, importlib
sys.path.insert(0, "distill")
import numpy as np, pandas as pd
import kdlib as K
importlib.reload(K)
try:
    display
except NameError:
    display = print

import torch, torch.nn as nn
device, amp = K.setup(SEED)
STUDENT = f"S{3 if MAX_LEN >= 512 else 4}_codet5s_L{LAYERS}_len{MAX_LEN}" + ("_domtok" if DOMAIN_TOK else "")
d = K.load_data(sample=SAMPLE, test_sample=TEST_SAMPLE, normalize=DOMAIN_TOK)
Xtr, Xdev = K.rows(d, d["idx_tr"]), K.rows(d, d["idx_dev"])
Ytr, Ydev = d["Y"][d["idx_tr"]], d["Y"][d["idx_dev"]]

base = K.output_dir(f"kd_student_{STUDENT}")
if DOMAIN_TOK:
    tok_dir = f"{base}/tokenizer"
    if os.path.exists(f"{tok_dir}/tokenizer.json"):
        tok = K.load_tok(tok_dir)
    else:
        t = time.time(); tok = K.train_domain_tokenizer(Xtr, NEW_VOCAB, MIN_FREQ, MAX_LEN); tok.save_pretrained(tok_dir)
        print(f"trained tokenizer, vocab {len(tok)} in {time.time() - t:.0f}s")
else:
    tok = K.load_tok(MODEL_ID)
t = time.time()
S_tr, S_dev = K.pretokenize(tok, Xtr, MAX_LEN), K.pretokenize(tok, Xdev, MAX_LEN)
L = np.array([len(s) for s in S_dev])
print(f"tokenised in {time.time() - t:.0f}s | dev mean {L.mean():.1f} tokens, {100 * (L >= MAX_LEN).mean():.2f}% truncated")

st_path = SOFT_TARGETS or (K.find_files("soft_targets.npz") or [None])[0]
Ztr = None
if "kd" in VARIANTS:
    assert st_path, "no soft_targets.npz found (run kd3 or set SOFT_TARGETS)"
    st = np.load(st_path); full = dict(zip(st["idx"].tolist(), st["z"]))
    Ztr = np.array([full.get(i, (np.nan, np.nan)) for i in d["idx_tr"]], np.float32)
    print(f"soft targets {st_path}: cover {100 * (~np.isnan(Ztr[:, 0])).mean():.1f}% of train rows")

def build_student():
    model = K.make_classifier(K.build_encoder(MODEL_ID))
    if INIT_CKPT:
        model.load_state_dict(torch.load(INIT_CKPT, map_location="cpu")); print("init from", INIT_CKPT)
    K.truncate_layers(model.encoder, LAYERS)
    if DOMAIN_TOK:
        old = model.encoder.get_input_embeddings().weight.data.clone()
        W = K.fvt_embeddings(old, K.codet5_bpe(MODEL_ID), tok)
        emb = nn.Embedding(W.shape[0], W.shape[1]); emb.weight.data.copy_(W)
        model.encoder.set_input_embeddings(emb); model.encoder.config.vocab_size = W.shape[0]
    print(f"student: {K.n_layers(model.encoder)} layers, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    return model.to(device)

for variant in VARIANTS:
    if SKIP_DONE and K.find_done(f"kd_student_{STUDENT}_{variant}_seed{SEED}", "student_result.json"):
        print(f"== {STUDENT} / {variant}: already done, skipping"); continue
    out = K.output_dir(f"kd_student_{STUDENT}_{variant}_seed{SEED}")
    print(f"\n== {STUDENT} / {variant} ==")
    K.set_seed(SEED)
    model = build_student()
    K.restore_last(out)
    K.train_classifier(model, S_tr, Ytr, S_dev, Ydev, tok.pad_token_id, device, amp, out, epochs=EPOCHS, bs=BS,
                       micro_bs=MICRO_BS, lr=LR, head_lr=HEAD_LR, emb_lr=EMB_LR if DOMAIN_TOK else None,
                       evals_per_epoch=EVALS_PER_EPOCH, seed=SEED, Ztr=Ztr if variant == "kd" else None,
                       alpha=ALPHA, T=KD_T, max_steps=MAX_STEPS)
    Pdev_model = K.sigmoid(K.predict_logits(model, S_dev, tok.pad_token_id, device, amp))
    Pdev = K.regex_or(Pdev_model, Xdev)
    thr = K.best_thresholds(Ydev, Pdev)
    thr_model = K.best_thresholds(Ydev, Pdev_model)   # the model alone, no regex rule (see no_regex below)
    timing, Pte = {}, None
    for padding in ["dynamic", "max"]:
        P, rt, gf = K.benchmark_classifier(model, tok, d["Xte"], MAX_LEN, device, amp, padding, BENCH_BS, REPS)
        timing[padding] = {"runtime_s": rt, "gflops": gf}
        Pte = P if Pte is None else Pte
        print(f"{padding:7s} padding: runtime {rt:.1f}s, {gf:,.0f} GFLOPs")
    # The regex OR reads the FULL text, so with MAX_LEN 256 it rescues MAT tags the model never saw
    # (S4: dev mean F1 0.891 without it). Record both, so the numbers are comparable with final/,
    # which has no regex.
    no_regex = {"dev": K.scores(Ydev, Pdev_model, thr_model), "test": K.scores(d["Yte"], Pte, thr_model),
                "thresholds": thr_model}
    print(f"without the regex rule: dev mean F1 {no_regex['dev']['Average']['f1']:.4f} | "
          f"test mean F1 {no_regex['test']['Average']['f1']:.4f}")
    Pte = K.regex_or(Pte, d["Xte"])            # string check, outside the timed region like tokenisation
    res_te = K.scores(d["Yte"], Pte, thr)
    display(K.score_table(res_te))
    # export: encoder/, tokenizer/, head.pt, meta.json
    model.encoder.save_pretrained(f"{out}/encoder"); tok.save_pretrained(f"{out}/tokenizer")
    torch.save(model.head.state_dict(), f"{out}/head.pt")
    if os.path.exists(f"{out}/last.pt"):
        os.remove(f"{out}/last.pt")
    K.save_student_result(out, student=STUDENT, variant=variant, seed=SEED,
                          config=dict(model_id=MODEL_ID, init_ckpt=INIT_CKPT, layers=LAYERS, domain_tok=DOMAIN_TOK,
                                      max_len=MAX_LEN, alpha=ALPHA, T=KD_T, soft_targets=st_path, epochs=EPOCHS,
                                      normalize_whitespace=DOMAIN_TOK, regex_or=True, bench_bs=BENCH_BS),
                          dev_probs=Pdev, dev_labels=Ydev, thresholds=thr, test_scores=res_te, timing=timing,
                          extra={"no_regex": no_regex})
    del model; gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None
