# Paper brief: NLBSE'27 tool competition submission (code classification)

Upload every file in this folder. Task: write our competition paper.

## The paper
- Venue: NLBSE'27 Tool Competition, multitask code classification (vulnerability + MAT/technical debt)
  on MADE-WIC. Check the format and page limit at https://nlbse2027.github.io/tool/ (IEEE
  conference style is usual for NLBSE tool papers).
- Required content (01_competition_readme.md, "Participation"): model architecture and
  preprocessing; training and tuning procedure; results on the public test split; open-source code
  and how to reproduce.
- Cite the competition and MADE-WIC entries given at the end of 01_competition_readme.md.
- Use what you already know from our earlier DIRA/RIVA discussions for framing and background.

## Our submission
**f512_h8, seed-0 checkpoint**: CodeT5-small encoder truncated to 4 layers, 32k domain BPE tokenizer,
padding-robust wrapper, Taylor width pruning to FFN 512 / 8 heads, per-class thresholds tuned on dev.
22.9M params. 3-seed mean: dev F1 0.9349 ± 0.0003, public F1 0.9375 ± 0.0005, ~19.0 s, 58,354 GFLOPs,
score 0.9548 (CodeBERT baseline: 0.730).

**Authoritative numbers: 02_final_results.md** (round 1 + round 2). Where other files disagree, it wins.
Round 2's numbers come from the saved Kaggle run (09_round2_log.txt, 10_f9_round2.log, 13_f9_runs_round2.csv). Report only these runs.

## Story in one paragraph
The score rewards compute heavily (0.01 F1 ≈ 30 s ≈ 90k GFLOPs), so we built the smallest model that
keeps the best F1: depth cut, domain tokenizer, padding-independent cost, width pruning. Larger
models (up to 7B) and distillation did not raise F1. Error analysis shows why: remaining errors are
label noise and labels determined by text the input does not contain (04_error_analysis.md). Round 2
tested F1 levers (seeds, label smoothing, EMA, longer training, train-on-all); none beat seed noise,
which supports the ceiling finding.

## Files
| File | What |
|---|---|
| 01_competition_readme.md | Task, data, evaluation, baseline, rules, citations |
| 02_final_results.md | Final tables: depth sweep, width pruning, round-2 levers, recommendation |
| 03_all_experiments.md | Every model the team tried (CodeBERT, CodeT5, UniXcoder, CodeT5+, Qwen, KD students) |
| 04_error_analysis.md | What limits F1, gate by gate, with numbers |
| 05_final_method.md | Design of the final sweep (padding-robust wrapper, pruning) |
| 06_distillation_plan.md | Teacher-ensemble distillation plan (KD tried, little gain) |
| 07_flib.py | Training / pruning / eval code (for method details) |
| 08_round1_log.txt, 09_round2_log.txt | Printed output of the round-1 and round-2 runs |
| 10_f9_round2.log, 13_f9_runs_round2.csv | Final timing, scores and bootstrap for all 13 dev-selected runs |
| 11_codebert_baseline.csv | Official baseline scores |
| 12_lexical_probes.json | TF-IDF / kNN probes (lexical baselines) |

Code: the GitHub repo (`final/` directory; `final/notebooks/colab_all.ipynb` reruns everything on a T4).
