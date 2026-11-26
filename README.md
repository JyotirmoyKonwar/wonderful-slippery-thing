# NLBSE'27 Tool Competition: Code Classification (submission)

One small multitask model that reads a C/C++ function and predicts two labels at once:
**vulnerability** and **self-admitted technical debt (SATD, `MAT` in the dataset)**.

| | Mean F1 | Vuln F1 | SATD F1 | Runtime (s) | GFLOPs | **Score** |
|---|---|---|---|---|---|---|
| **This submission** (`L4_prune_f512_h8_s0`, 22.9M params) | **0.9390** | 0.943 | 0.935 | 23.9 | 66,920 | **0.9541** |
| CodeBERT baseline (official) | 0.910 | | | 192.1 | 2,666,510 | 0.7299 |

Public `test` split (30,655 functions), Google Colab T4, the organisers' evaluation loop.
`score = 0.6·F1 + 0.2·(1000 − runtime)/1000 + 0.2·(3,000,000 − GFLOPs)/3,000,000`.

## The model

```
Function text ─► domain tokenizer (32k BPE, whitespace normaliser built in)
              ─► CodeT5-small encoder: 4 of 6 blocks, FFN 2048→512 (pruned), 8 heads
              ─► masked mean pooling ─► Linear-GELU-Linear ─► 2 logits [vulnerability, SATD]
```

Trained in two stages: (1) "S3", 4 pretrained CodeT5-small blocks with the embeddings transferred onto
a domain tokenizer, 5 epochs; (2) structured width pruning of every FFN to a quarter by Taylor
importance, 3 recovery epochs. At inference `PackedT5` runs the linear layers on real tokens only, so
the cost does not depend on how the caller pads. See [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

## Repository layout

```
nlbse_cc/                  the package (modular training + inference code)
  config.py                the exact recipe of the final model (Config, StageConfig)
  data.py                  dataset, whitespace normalisation, dev split, batching
  tokenizer.py             domain BPE tokenizer, built-in normaliser, Fast Vocabulary Transfer
  model.py                 Classifier, CodeT5 init, export / load
  pruning.py               Taylor importance, structured FFN/head pruning
  train.py                 training loop (resumable, dev-selected), batched prediction
  metrics.py               F1, dev threshold tuning, competition score
  inference.py             PackedT5, SubmissionModel, the official evaluation loop, checks
  pipeline.py              the end-to-end pipeline as resumable stages
scripts/
  train.py                 end-to-end training  -> runs/final/export
  evaluate.py              official evaluation loop + score for an exported model
  predict.py               predictions for a CSV/JSONL/Parquet file, a dataset split or inline code
notebooks/
  end_to_end.ipynb         the whole pipeline in one notebook (train -> evaluate -> predict), Colab-ready
artifacts/
  results.json             the reported numbers of the final model
  final_model/             put the exported weights here (see its README)
docs/DOCUMENTATION.md      method, design decisions, ablations, reproducibility
```

## Quick start

```bash
pip install -r requirements.txt
```

**Train end to end** (roughly 1–1.5 h on a T4; resumable, re-run to continue):

```bash
python scripts/train.py --export-dir artifacts/final_model
```

A few-minute pipeline check on a subsample (CPU is fine):

```bash
python scripts/train.py --smoke
```

**Score** an exported model with the organisers' loop (runtime is leaderboard-comparable on a T4 only):

```bash
python scripts/evaluate.py --model-dir artifacts/final_model
```

**Predict**:

```bash
python scripts/predict.py --model-dir artifacts/final_model --input functions.csv --output predictions.csv
```

```python
from nlbse_cc import SubmissionModel
model = SubmissionModel("artifacts/final_model", device="cuda")
model.predict(["int f(char *s) { char b[8]; strcpy(b, s); return 0; }"])   # -> [[vuln, satd]]
```

`SubmissionModel` is a drop-in for the official notebook: it takes `input_ids, attention_mask` and returns an
object with `.logits`; the dev-tuned thresholds are folded into the logits, so `sigmoid(logits) > 0.5` applies them,
and its tokenizer (`model.tokenizer`) accepts the raw `Function` column.

**Notebook**: open [notebooks/end_to_end.ipynb](notebooks/end_to_end.ipynb) (on Colab: T4 runtime, Run all).

## Data and rules

* Data: `NLBSE/nlbse27-code-comment-classification` from the Hugging Face Hub, only the `Function` column as input.
* Model selection and thresholds use a 10% stratified dev split of `train` only; the public `test` split is scored,
  never trained or tuned on.
* No regex or rule post-processing: one neural model predicts both labels.

## License

See [LICENSE](LICENSE).
