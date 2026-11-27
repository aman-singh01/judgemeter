"""judgemeter: measure how far an LLM judge can be trusted."""

__version__ = "0.1.0"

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
from judgemeter.report import ReliabilityReport

__all__ = [
    "AgreementResult",
    "ConsistencyReport",
    "ConsistencyResult",
    "PositionBiasResult",
    "PositionResult",
    "ReliabilityReport",
    "__version__",
    "agreement",
    "cohen_kappa",
    "confusion_matrix",
    "interpret_kappa",
    "label_distribution",
    "percent_agreement",
    "position_bias",
    "position_consistency",
    "rotations",
    "self_consistency",
    "self_consistency_many",
]
