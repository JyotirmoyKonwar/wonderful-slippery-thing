# What limits F1: error analysis (done between round 1 and round 2)

Scoring: score = 0.6·meanF1 + 0.2·max((1000−runtime_s)/1000, 0) + 0.2·max((3e6−GFLOPs)/3e6, 0),
runtime and GFLOPs as totals over the split (checked against the official CodeBERT_baseline notebook).
At our efficiency the two cost terms give 0.392 of a possible 0.400, so 0.96 would need mean F1 ≈ 0.946.
No model trained by the team exceeded 0.939.

## Where the score came from (CodeBERT baseline → our f512_h8)

| | CodeBERT baseline | f512_h8 | Gain |
|---|---|---|---|
| Mean F1 (×0.6) | 0.910 → 0.546 | 0.9375 → 0.5625 | +0.017 |
| Runtime (×0.2) | 192 s → 0.162 | 19 s → 0.196 | +0.034 |
| GFLOPs (×0.2) | 2.67M → 0.022 | 0.058M → 0.196 | +0.174 |
| Score | 0.730 | 0.9548 | +0.225 |

Steps: CodeT5-small encoder cut to 4 layers; 32k domain BPE tokenizer trained on the dataset
(shorter inputs, higher F1); padding-robust wrapper (length-sorted batching, trimmed padding, cost
independent of how the evaluator batches, identical outputs); per-class thresholds tuned on dev;
Taylor width pruning to FFN 512 / 8 heads (halved compute, no F1 loss).

## Bigger models do not help

| Model | Params | Mean F1 |
|---|---|---|
| CodeBERT | 125M | 0.910 |
| UniXcoder | 126M | 0.935 |
| CodeT5-small (6 layers) | 36M | 0.930 |
| CodeT5-small + domain tokenizer (6 layers) | 36M | 0.939 |
| CodeT5+ 770M | 770M | 0.916 (trained on only 60k of 193k rows) |
| Qwen2.5-Coder 7B QLoRA | 7B | 0.744 (trained on a small subset) |

Every model from 36M to 126M stops at about 0.95 vulnerability F1. The only F1 gain came from the
tokenizer, not size. Caveat: the large models were never trained on full data.

## Gate-by-gate diagnosis

| Possible cause | Finding | Fixable? |
|---|---|---|
| Model capacity | Models 3–4× bigger reach the same F1 | No |
| Truncation at 512 tokens | 0.3% of functions too long; no label cue in the cut part | No |
| Contradicting duplicates in train | 85 rows of 214k | Not worth it |
| Unlearned vulnerability rules | Model applies them perfectly (below) | Nothing left |
| Label depends on text not in the input | Main limit | No |
| Memorising noisy labels | Train loss → ~0.001 | Targeted by round 2 |
| Seed variance | ≈ ±0.0025 F1 run to run | Targeted by round 2 |

### Vulnerability
- MADE-WIC weakness labels largely come from 89 CWE-based heuristics (MADE-WIC paper,
  arXiv 2408.05163). Visible in the data: functions with memcpy/strcpy/sprintf, or a switch
  without default, are labelled vulnerable 99–100% of the time (switch-without-default 0.999).
  The model gets every one of these right.
- Remaining errors are in functions showing none of these signals. The original dataset includes
  the leading comment above each function; the competition input drops it. That comment is likely
  where many labels came from, and no model can see it.
- Data contradicts itself: identical functions in train disagree 2.3% of the time; 17 public-test
  functions appear in train with the opposite label and the model gets exactly those 17 wrong.
- Two projects are mostly noise: error rate 25% on qemu, 20% on FFmpeg (Devign-sourced rows,
  known for unreliable labels).
- Copying the label of the nearest training example (lexical kNN) did worse than the model
  (see 12_lexical_probes.json).

### MAT (technical debt)
- Public test: 505 MAT positives, model finds 447, misses 58.
- Almost every hit has a TODO/FIXME/XXX/HACK comment. None of the 58 misses has one; 38 of the 58
  have no comment at all.
- Adding a TODO/FIXME rule on top of the model lowered F1 (more false alarms than finds).
- At most ~5 misses look like genuine debt: worth about +0.001 score.
- MAT recall stops at 0.84–0.88 with precision ≈ 0.99 for every model; probabilities are almost
  all near 0 or 1.

## Conclusion
The remaining errors are mostly label noise and labels decided by text outside the input. Round 2
therefore targeted variance and memorisation (seeds, label smoothing, EMA, longer recovery,
train-on-all). Expected +0.002 to +0.005 F1; observed: no lever beat seed noise (see 02_final_results.md).
