"""Figures for the NLBSE'27 paper. Run with a Python that has matplotlib + numpy:
    python3 paper/figs/make_figs.py <scratch_dir_with_len_npys> <round1+2 notebook text dump>
Numbers not read from files are copied from RESULTS.md / results_cb.md / f9 output."""
import json, re, sys, os
import numpy as np
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
S = sys.argv[1]; LOG = sys.argv[2]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Times New Roman"],
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
    "axes.edgecolor": "#898781", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.5, "axes.axisbelow": True,
})
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", magenta="#e87ba4",
         green="#008300", violet="#6250d6", red="#e34948", gray="#898781", ink2="#52514e")
W1 = 3.45  # IEEE column width (in)

# ---------------------------------------------------------------- Fig: dataset
Ld = np.load(f"{S}/len_dom.npy"); Lb = np.load(f"{S}/len_base.npy")
st = json.load(open(f"{HERE}/data_stats.json"))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 1.3), gridspec_kw=dict(width_ratios=[1, 1.0], wspace=0.75))
bins = np.arange(0, 700, 16)
for L, lab, col in [(Lb, "CodeT5 tokenizer (mean 168)", C["gray"]), (Ld, "ours (mean 150)", C["blue"])]:
    h, e = np.histogram(np.minimum(L, 690), bins=bins)
    a.step(e[:-1], h / len(L) * 100, where="post", color=col, lw=1.2, label=lab)
a.axvline(512, color=C["ink2"], lw=0.8, ls=(0, (3, 2)))
a.text(520, 3.2, "512-token\nlimit", fontsize=6, color=C["ink2"], va="top")
a.set_xlabel("Tokens per function (validation split)"); a.set_ylabel("% of functions")
a.set_xlim(0, 690); a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.2, 1.02), handlelength=1.4)
# (b) rule-like signals
sig = st["signals"]; cm = st["comments_train"]
rows = [("TODO/FIXME/XXX/HACK tag", cm["P(m|tag)"] * 100, cm["has_tag"] * 100, "MAT"),
        ("calls sprintf()", sig["sprintf"]["P(v)"] * 100, sig["sprintf"]["cov"] * 100, "Vuln"),
        ("calls memset()", sig["memset"]["P(v)"] * 100, sig["memset"]["cov"] * 100, "Vuln"),
        ("calls memcpy()", sig["memcpy"]["P(v)"] * 100, sig["memcpy"]["cov"] * 100, "Vuln"),
        ("calls kfree() (no rule)", sig["kfree"]["P(v)"] * 100, sig["kfree"]["cov"] * 100, "Vuln")]
y = np.arange(len(rows))[::-1]
for yi, (lab, p, cov, task) in zip(y, rows):
    col = C["orange"] if task == "MAT" else C["blue"]
    b.barh(yi, p, height=0.55, color=col, edgecolor="none")
    b.text(p + 1.5, yi, f"{p:.1f}%", va="center", fontsize=6.2, color="#0b0b0b")
base_v = st["rates"]["train_v"] * 100; base_m = st["rates"]["train_m"] * 100
b.axvline(base_v, color=C["blue"], lw=0.8, ls=(0, (3, 2)))
b.text(base_v + 1, 4.55, f"base rate, vuln {base_v:.0f}%", fontsize=5.6, color=C["blue"], va="bottom")
b.text(1, 4.55 + 0.0, "", fontsize=5.6)
b.set_yticks(y); b.set_yticklabels([f"{r[0]}\n({r[2]:.1f}% of train)" for r in rows], fontsize=6.2, linespacing=1.0); b.tick_params(axis="y", length=0); b.set_xlim(0, 118); b.set_ylim(-0.6, 4.95)
b.set_xticks([0, 25, 50, 75, 100]); b.spines["left"].set_visible(False)
b.set_xlabel("P(label = 1 | signal present), train split")
b.grid(axis="y", visible=False)
a.text(-0.14, 1.0, "(a)", transform=a.transAxes, fontsize=8, weight="bold", va="bottom")
b.text(-0.62, 1.0, "(b)", transform=b.transAxes, fontsize=8, weight="bold", va="bottom")
fig.savefig(f"{HERE}/fig_data.png", dpi=600, bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ---------------------------------------------------------------- Fig: F1 vs GFLOPs
pts = [  # name, GFLOPs, val mean F1, group
    ("CodeBERT baseline", 2666510, 0.910, "other"), ("UniXcoder", 1181014, 0.935, "other"),
    ("CodeT5+ 770M", 3574974, 0.916, "other"),
    ("CodeT5-small", 278000, 0.930, "full"), ("+ domain tokenizer", 173883, 0.939, "full"),
    ("L4", 116650, 0.9378, "depth"), ("L3", 87493, 0.9304, "depth"), ("L2", 58335, 0.9194, "depth"),
    ("L2 + KD", 58335, 0.9249, "depth"),
    ("F1024 H8", 77786, 0.9374, "width"), ("F1024 H4", 58354, 0.9302, "width"),
    ("F512 H6", 48639, 0.9366, "width"), ("F512 H4", 38923, 0.9317, "width"),
    ("F512 H4 + self-KD", 38923, 0.9336, "width"),
]
sty = dict(other=(C["gray"], "o", "Other backbones"), full=(C["violet"], "s", "CodeT5-small (6 blocks)"),
           depth=(C["orange"], "v", "Depth pruning"), width=(C["aqua"], "D", "Width pruning of L4"))
fig, ax = plt.subplots(figsize=(W1, 2.25))
ax.axvspan(3.0e6, 5e6, color="#f0efec", lw=0)
ax.text(3.1e6, 0.9435, "FLOPs\nterm = 0", fontsize=5.6, color=C["ink2"], va="top")
for g, (col, mk, lab) in sty.items():
    P = [p for p in pts if p[3] == g]
    ax.scatter([p[1] for p in P], [p[2] for p in P], s=16, marker=mk, color=col, edgecolor="white", linewidth=0.5, label=lab, zorder=3)
ax.errorbar([58354], [0.9375], yerr=[0.0010], fmt="*", ms=9, color=C["red"], mec="white", mew=0.5,
            elinewidth=0.8, capsize=1.5, zorder=4, label="Ours, F512 H8 (3 seeds)")
off = {"CodeBERT baseline": (-4, -7, "right"), "UniXcoder": (0, 5, "center"), "CodeT5+ 770M": (0, 5, "center"),
       "CodeT5-small": (4, -6, "left"), "+ domain tokenizer": (5, 1, "left"), "L4": (0, 4, "center"),
       "L3": (5, -2, "left"), "L2": (5, -2, "left"), "L2 + KD": (5, -2, "left"), "F1024 H8": (3, -7, "left"),
       "F1024 H4": (0, -8, "center"), "F512 H6": (-4, -1, "right"), "F512 H4": (-4, -5, "right"),
       "F512 H4 + self-KD": (5, -2, "left")}
for n, x, yv, g in pts:
    dx, dy, ha = off[n]
    ax.annotate(n.replace("CodeT5+ 770M", "CodeT5+\n770M"), (x, yv), xytext=(dx, dy), textcoords="offset points", fontsize=5.6, ha=ha, color=C["ink2"])
ax.annotate("F512 H8", (58354, 0.9375), xytext=(0, 7), textcoords="offset points", fontsize=6, ha="center", color=C["red"], weight="bold")
ax.set_xscale("log"); ax.set_xlim(1.6e4, 5e6); ax.set_ylim(0.9115, 0.944)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1e3:g}k" if v < 1e6 else f"{v/1e6:g}M"))
ax.set_xlabel("GFLOPs on the validation split (log scale)"); ax.set_ylabel("Mean F1 (validation)")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.34, 0.0), handletextpad=0.3, borderaxespad=0.2, ncol=1)
fig.savefig(f"{HERE}/fig_tradeoff.png", dpi=600, bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ---------------------------------------------------------------- Fig: recovery curves
txt = open(LOG).read()
runs = ["L4_prune_f1024_h8_s0", "L4_prune_f512_h8_s0", "L4_prune_f512_h6_s0", "L4_prune_f1024_h4_s0", "L4_prune_f512_h4_s0"]
names = {"L4_prune_f1024_h8_s0": "F1024 H8", "L4_prune_f512_h8_s0": "F512 H8", "L4_prune_f512_h6_s0": "F512 H6",
         "L4_prune_f1024_h4_s0": "F1024 H4", "L4_prune_f512_h4_s0": "F512 H4"}
cols = {"L4_prune_f1024_h8_s0": C["blue"], "L4_prune_f512_h8_s0": C["red"], "L4_prune_f512_h6_s0": C["aqua"],
        "L4_prune_f1024_h4_s0": C["yellow"], "L4_prune_f512_h4_s0": C["violet"]}
fig, ax = plt.subplots(figsize=(W1, 1.45))
for r in runs:
    seg = txt.split(f"===== {r} ")[1].split("\n===== ")[0]
    v = [(int(s), float(f)) for s, f in re.findall(r"\[dev\] step (\d+): .*?mean ([0-9.]+)", seg)]
    xs = np.array([s for s, _ in v]) / 6036; ys = [f for _, f in v]
    ax.plot(xs, ys, color=cols[r], lw=1.3 if "f512_h8" in r else 1.0, marker="o", ms=2.2, label=names[r], zorder=3 if "f512_h8" in r else 2)
ax.axhline(0.9329, color=C["ink2"], lw=0.8, ls=(0, (3, 2)))
ax.text(0.2, 0.93305, "unpruned L4 parent (best dev F1)", fontsize=5.8, color=C["ink2"], va="bottom")
ax.set_xlim(0.15, 3.1); ax.set_ylim(0.919, 0.9365); ax.set_xticks([0.25, 1, 2, 3]); ax.set_xticklabels(["0.25", "1", "2", "3"])
ax.set_xlabel("Recovery epochs after pruning"); ax.set_ylabel("Dev mean F1")
ax.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.98), columnspacing=0.9, handlelength=1.4, handletextpad=0.3)
fig.savefig(f"{HERE}/fig_recovery.png", dpi=600, bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ---------------------------------------------------------------- Fig: where score is lost
models = [("CodeBERT baseline", 0.910, 192.1, 2666510), ("UniXcoder", 0.935, 127.3, 1181014),
          ("CodeT5-small", 0.930, 72.4, 278000), ("+ domain tokenizer", 0.939, 44.2, 173883),
          ("+ depth: L4", 0.9378, 21.7, 116650), ("+ width: F512 H8 (ours)", 0.9375, 17.7, 58354)]
fig, ax = plt.subplots(figsize=(W1, 1.55))
yy = np.arange(len(models))[::-1]
segs = [("F1:  0.6(1 − F1)", C["blue"]), ("runtime:  0.2 t/1000", C["yellow"]), ("GFLOPs:  0.2 G/3M", C["orange"])]
for yi, (n, f1, t, g) in zip(yy, models):
    parts = [0.6 * (1 - f1), 0.2 * t / 1000, 0.2 * g / 3e6]
    left = 0
    for (lab, col), p in zip(segs, parts):
        ax.barh(yi, p, left=left, height=0.6, color=col, edgecolor="white", linewidth=0.8)
        left += p
    ax.text(left + 0.004, yi, f"score {1-left:.3f}", va="center", fontsize=6, color="#0b0b0b")
ax.set_yticks(yy); ax.set_yticklabels([m[0] for m in models])
ax.set_xlim(0, 0.33); ax.set_xlabel("Score lost to each term (segments sum to 1 − score)")
ax.grid(axis="y", visible=False)
from matplotlib.patches import Patch
ax.legend([Patch(color=c) for _, c in segs], [l for l, _ in segs], frameon=False, ncol=1, loc="lower right",
          handlelength=1, handleheight=0.8, handletextpad=0.4, bbox_to_anchor=(1.0, 0.18))
fig.savefig(f"{HERE}/fig_score.png", dpi=600, bbox_inches="tight", pad_inches=0.02); plt.close(fig)
print("ok")
