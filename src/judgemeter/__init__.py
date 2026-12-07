"""judgemeter: measure how far an LLM judge can be trusted."""

__version__ = "0.2.0"

from judgemeter.adapters import (
    Alignment,
    JudgeRecord,
    align,
    bin_labeler,
    deepeval_metric_names,
    from_deepeval,
    load_promptfoo,
    threshold_labeler,
)
from judgemeter.agreement import (
    AgreementResult,
    agreement,
    cohen_kappa,
    confusion_matrix,
    interpret_kappa,
    label_distribution,
    percent_agreement,
)
from judgemeter.consistency import (
    ConsistencyReport,
    ConsistencyResult,
    self_consistency,
    self_consistency_many,
)
from judgemeter.position import (
    PositionBiasResult,
    PositionResult,
    position_bias,
    position_consistency,
    rotations,
)
from judgemeter.protocol import StabilityBiasCheck, stability_bias_check
from judgemeter.report import ReliabilityReport

__all__ = [
    "AgreementResult",
    "Alignment",
    "JudgeRecord",
    "ConsistencyReport",
    "ConsistencyResult",
    "PositionBiasResult",
    "PositionResult",
    "ReliabilityReport",
    "StabilityBiasCheck",
    "__version__",
    "agreement",
    "align",
    "bin_labeler",
    "cohen_kappa",
    "confusion_matrix",
    "deepeval_metric_names",
    "from_deepeval",
    "interpret_kappa",
    "label_distribution",
    "load_promptfoo",
    "percent_agreement",
    "position_bias",
    "position_consistency",
    "rotations",
    "self_consistency",
    "self_consistency_many",
    "stability_bias_check",
    "threshold_labeler",
]
