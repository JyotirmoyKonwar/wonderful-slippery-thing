"""End-to-end training pipeline of the final model, as resumable stages:

  1. data       official train/test, whitespace-normalised, 10% stratified dev split
  2. tokenizer  32k domain BPE on the train rows (whitespace normaliser built in)
  3. stage 1    "S3": 4 CodeT5-small blocks + FVT embeddings, 5 epochs, dev-selected
  4. stage 2    Taylor importance -> prune FFN 2048 -> 512 (8 heads kept) -> 3 recovery epochs at half LR
  5. finalize   dev thresholds, validation scores, equivalence checks, export

Every stage writes to `work_dir/<stage>/` and is skipped when its output exists, so re-running continues
where a crash or disconnect stopped it (training itself also resumes from last.pt).
"""

import copy
import os
import time

import numpy as np
import torch

from .config import DATASET, Config
from .data import load_data, pretokenize, rows
from .inference import PackedT5, analytic_gflops, check_equivalence
from .metrics import best_thresholds, score_table, scores, sigmoid
from .model import Classifier, export_model, init_from_codet5, n_params
from .pruning import prune_encoder, taylor_importance
from .tokenizer import check_tokenizer_normalizes, load_tok, train_domain_tokenizer
from .train import predict_logits, train_classifier
from .utils import hardware, save_json, set_seed, setup

HALF_TOL = 0.05   # max |dlogit| accepted between plain and packed model under fp16/bf16 autocast


class Pipeline:
    def __init__(self, cfg: Config, work_dir="runs/final", data_dir="", device=None):
        self.cfg = cfg                      # use cfg.smoke_version() for a smoke test
        self.work = work_dir + ("_smoke" if self.cfg.smoke else "")
        self.data_dir = data_dir
        os.makedirs(self.work, exist_ok=True)
        self.device, self.amp = setup(self.cfg.seed, device)
        self.max_steps = 30 if self.cfg.smoke else 0
        self.log_every = 10 if self.cfg.smoke else 200

    def path(self, *p):
        return os.path.join(self.work, *p)

    # ------------------------------------------------------------------ 1. data
    def load_data(self):
        c = self.cfg
        self.d = load_data(self.data_dir, sample=3000 if c.smoke else 0, test_sample=1000 if c.smoke else 0,
                           dev_frac=c.dev_frac)
        d = self.d
        self.Xtr, self.Xdev = rows(d, d["idx_tr"]), rows(d, d["idx_dev"])
        self.Ytr, self.Ydev = d["Y"][d["idx_tr"]], d["Y"][d["idx_dev"]]
        return d

    # ------------------------------------------------------------------ 2. tokenizer
    def build_tokenizer(self):
        c, out = self.cfg, self.path("tokenizer")
        if os.path.exists(os.path.join(out, "tokenizer.json")):
            self.tok = load_tok(out)
            print("tokenizer: reusing", out)
        else:
            t = time.time()
            self.tok = train_domain_tokenizer(self.Xtr, out, c.vocab_size, c.min_freq, c.max_len)
            print(f"trained the domain tokenizer ({len(self.tok)} tokens) in {time.time() - t:.0f}s -> {out}")
        self.pad = self.tok.pad_token_id
        t = time.time()
        self.S_tr = pretokenize(self.tok, self.Xtr, c.max_len)
        self.S_dev = pretokenize(self.tok, self.Xdev, c.max_len)
        self.S_te = pretokenize(self.tok, self.d["Xte"], c.max_len)
        L = np.array([len(x) for x in self.S_dev])
        print(f"tokenised in {time.time() - t:.0f}s | dev mean {L.mean():.1f} tokens, "
              f"{100 * (L >= c.max_len).mean():.2f}% truncated")
        return self.tok

    # ------------------------------------------------------------------ 3. stage 1 (S3)
    def train_stage1(self):
        c, out = self.cfg, self.path("stage1_s3")
        set_seed(c.seed)
        model = init_from_codet5(self.tok, c.layers).to(self.device)
        print(f"stage 1 model: {c.layers} blocks, {n_params(model) / 1e6:.1f}M params")
        if os.path.exists(os.path.join(out, "done")):
            model.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location=self.device))
            print("stage 1: reusing", out)
        else:
            train_classifier(model, self.S_tr, self.Ytr, self.S_dev, self.Ydev, self.pad, self.device, self.amp,
                             out, c.stage1, seed=c.seed, max_steps=self.max_steps, log_every=self.log_every)
            self._finish(out)
        self.s3 = model
        return model

    # ------------------------------------------------------------------ 4. stage 2 (prune + recover)
    def train_stage2(self):
        c, out = self.cfg, self.path("stage2_pruned")
        os.makedirs(out, exist_ok=True)
        set_seed(c.seed)
        # start from a copy of the S3 weights (stage 1 stays untouched)
        model = Classifier(copy.deepcopy(self.s3.encoder))
        model.head.load_state_dict(self.s3.head.state_dict())
        model = model.to(self.device)
        imp_path = os.path.join(out, "importance.pt")   # reused on resume, so the kept units never change
        if os.path.exists(imp_path):
            imp = torch.load(imp_path)
        else:
            t = time.time()
            imp = taylor_importance(model, self.S_tr, self.Ytr, self.pad, self.device,
                                    n_batches=c.prune_batches, seed=c.seed)
            torch.save(imp, imp_path)
            print(f"Taylor importance in {time.time() - t:.0f}s")
        print("head importance share:", (imp["head"] / imp["head"].sum()).numpy().round(3))
        kept = prune_encoder(model.encoder, imp, c.d_ff, c.n_heads)
        save_json(kept, os.path.join(out, "pruned_units.json"))
        print(f"pruned to d_ff={model.encoder.config.d_ff}, heads={model.encoder.config.num_heads}, "
              f"{n_params(model) / 1e6:.1f}M params")
        if os.path.exists(os.path.join(out, "done")):
            model.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location=self.device))
            print("stage 2: reusing", out)
        else:
            train_classifier(model, self.S_tr, self.Ytr, self.S_dev, self.Ydev, self.pad, self.device, self.amp,
                             out, c.stage2, seed=c.seed, max_steps=self.max_steps, log_every=self.log_every)
            self._finish(out)
        self.model = model
        return model

    @staticmethod
    def _finish(out):
        if os.path.exists(os.path.join(out, "last.pt")):
            os.remove(os.path.join(out, "last.pt"))   # optimiser state, only needed for resuming
        open(os.path.join(out, "done"), "w").close()

    # ------------------------------------------------------------------ 5. finalize
    def finalize(self, export_dir=None):
        """Dev thresholds, validation scores, PackedT5 equivalence (fp32 and half), tokenizer normalisation
        check, export. Returns the result dict (also written to export_dir/result.json)."""
        c, model, dev = self.cfg, self.model.eval(), self.device
        export_dir = export_dir or self.path("export")
        packed = PackedT5(model, c.max_len).eval()
        Pdev = sigmoid(predict_logits(packed, self.S_dev, self.pad, dev, self.amp, bs=600))
        thr = best_thresholds(self.Ydev, Pdev)
        Pte = sigmoid(predict_logits(packed, self.S_te, self.pad, dev, self.amp, bs=600))
        res_dev, res_te = scores(self.Ydev, Pdev, thr), scores(self.d["Yte"], Pte, thr)
        eq = check_equivalence(model, packed, self.S_te, self.pad, dev, max_len=c.max_len)
        print(f"thresholds {thr} | PackedT5 vs plain (fp32, padded to {c.max_len}): max |dlogit| = {eq:.2e}")
        assert eq < 1e-3, "PackedT5 changed the predictions"
        eq_half = check_equivalence(model, packed, self.S_te, self.pad, dev, max_len=c.max_len, dtype=torch.float16)
        print(f"same under fp16 autocast: max |dlogit| = {eq_half:.2e} (tolerance {HALF_TOL})")
        if eq_half > HALF_TOL:
            print("!! WARNING: PackedT5 differs from the plain model under fp16; check before submitting")
        if not self.data_dir:   # raw Hub text in -> same ids as normalised text
            from datasets import load_dataset
            raw = list(load_dataset(DATASET, split="test")["Function"])
            n_bad = check_tokenizer_normalizes(self.tok, raw)
            print(f"tokenizer on raw vs normalised text: {n_bad} differing rows of 2000")
            assert n_bad == 0, "the tokenizer does not reproduce normalize_ws()"
        ag = analytic_gflops(model, self.S_te, c.max_len)
        print(f"analytic GFLOPs on the validation split: {ag['total']:,.0f} "
              f"(linear {ag['linear']:,.0f}, attention {ag['attention']:,.0f})")
        print("dev:"); print(score_table(res_dev))
        print("validation (public test split):"); print(score_table(res_te))
        mcfg = dict(name="L4_prune_f512_h8_s0", layers=c.layers, d_ff=model.encoder.config.d_ff,
                    num_heads=model.encoder.config.num_heads, max_len=c.max_len, thresholds=thr, seed=c.seed,
                    tokenizer_normalizes_whitespace=True, smoke=c.smoke)
        export_model(export_dir, model, self.tok, mcfg)
        result = dict(mcfg, dev=res_dev, validation=res_te, equivalence_fp32=eq, equivalence_fp16=eq_half,
                      analytic_gflops_validation=ag, params_m=n_params(model) / 1e6, hardware=hardware(),
                      recipe=c.to_dict())
        save_json(result, os.path.join(export_dir, "result.json"))
        np.save(self.path("dev_probs.npy"), Pdev.astype(np.float32))
        np.save(self.path("val_probs.npy"), Pte.astype(np.float32))
        print(f"== done: dev mean F1 {res_dev['Average']['f1']:.4f} | "
              f"validation mean F1 {res_te['Average']['f1']:.4f} -> {export_dir}")
        return result

    def run(self, export_dir=None):
        self.load_data()
        self.build_tokenizer()
        self.train_stage1()
        self.train_stage2()
        return self.finalize(export_dir)
