"""nlbse_cc: training and inference for the NLBSE'27 code classification submission.

One multitask model: `Function` text -> pruned 4-block CodeT5-small encoder (domain tokenizer) -> 2 logits
[vulnerability, SATD (MAT)].

    from nlbse_cc import SubmissionModel
    model = SubmissionModel("artifacts/final_model", device="cuda")
    preds = model.predict(list_of_function_strings)      # int array [N, 2]
"""

from .config import Config, StageConfig
from .inference import PackedT5, SubmissionModel, official_evaluation
from .model import Classifier, export_model, load_model
from .pipeline import Pipeline

__all__ = ["Config", "StageConfig", "Pipeline", "Classifier", "PackedT5", "SubmissionModel",
           "official_evaluation", "export_model", "load_model"]
