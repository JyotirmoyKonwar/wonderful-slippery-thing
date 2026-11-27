"""Error analysis behind Table 1 and the 'Error analysis' paragraph of the paper.

    python paper/figs/error_analysis.py <data_dir> <run_dir> [<run_dir> ...]

<data_dir> is the load_from_disk dataset (data/nlbse27_wsnorm: splits train, test).
Each <run_dir> is a finished final/ run: it must hold val_probs.npy (validation-split
probabilities in dataset order) and result.json (with "thresholds"). Prints one block
per run plus a JSON line, so the numbers can be pasted into the paper.
Needs numpy and datasets only; no GPU.
"""
import json, re, sys
from collections import defaultdict
import numpy as np
from datasets import load_from_disk

SOURCE = {"Linux Kernel": "OSPR", "Chromium": "OSPR", "Mozilla Firefox": "OSPR",
          "qemu": "Devign", "FFmpeg": "Devign"}          # every other project is Big-Vul
TAG = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b", re.I)
COMMENT = re.compile(r"//|/\*")


def lab(s):
    return json.loads(s) if isinstance(s, str) else list(s)


def prf(y, p):
    tp = int((y & p).sum()); fp = int((~y & p).sum()); fn = int((y & ~p).sum())
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return pr, rc, 2 * pr * rc / max(pr + rc, 1e-12)


def main():
    d = load_from_disk(sys.argv[1])
    va, tr = d["test"], d["train"]
    Y = np.array([lab(s) for s in va["Label"]], bool)
    src = np.array([SOURCE.get(p, "Big-Vul") for p in va["Projectname"]])
    fn = va["Function"]
    tag = np.array([bool(TAG.search(f)) for f in fn])
    com = np.array([bool(COMMENT.search(f)) for f in fn])
    # validation functions that occur verbatim in train with the opposite label
    trl = defaultdict(set)
    for f, l in zip(tr["Function"], tr["Label"]):
        trl[f].add(tuple(lab(l)))
    flip = {k: np.array([i for i, f in enumerate(fn) if any(t[k] != Y[i, k] for t in trl.get(f, ()))], int)
            for k in (0, 1)}

    for run in sys.argv[2:]:
        P = np.load(f"{run}/val_probs.npy")
        thr = json.load(open(f"{run}/result.json"))["thresholds"]
        H = P >= np.array(thr)
        out = {"run": run, "thresholds": thr}
        for k, name in [(0, "vuln"), (1, "satd")]:
            pr, rc, f = prf(Y[:, k], H[:, k])
            out[name] = dict(precision=round(pr, 4), recall=round(rc, 4), f1=round(f, 4))
        out["mean_f1"] = round((out["vuln"]["f1"] + out["satd"]["f1"]) / 2, 4)
        err = Y[:, 0] != H[:, 0]
        out["vuln_by_source"] = {
            s: dict(rows=int((src == s).sum()), f1=round(prf(Y[src == s, 0], H[src == s, 0])[2], 4),
                    error_rate=round(err[src == s].mean(), 4), error_share=round(err[src == s].sum() / err.sum(), 4))
            for s in ("OSPR", "Big-Vul", "Devign")}
        pos = Y[:, 1]
        out["satd_positives"] = dict(
            total=int(pos.sum()), with_tag=int((pos & tag).sum()),
            tag_found=int((pos & tag & H[:, 1]).sum()),
            without_tag=int((pos & ~tag).sum()), without_tag_found=int((pos & ~tag & H[:, 1]).sum()),
            no_comment=int((pos & ~com).sum()),
            false_pos=int((~pos & H[:, 1]).sum()), false_pos_with_tag=int((~pos & H[:, 1] & tag).sum()))
        # MAT-ceiling: best F1 if every positive with a comment is found and nothing else is wrong
        out["satd_f1_ceiling_no_comment"] = round(2 * (pos & com).sum() / ((pos & com).sum() + pos.sum()), 4)
        out["flipped_duplicates"] = {
            name: dict(n=int(len(flip[k])), repeats_train_label=int((H[flip[k], k] != Y[flip[k], k]).sum()))
            for k, name in [(0, "vuln"), (1, "satd")]}
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
