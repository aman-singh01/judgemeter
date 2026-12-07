"""Cross-check: a judge can repeat itself and still be biased by answer order."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from judgemeter.consistency import ConsistencyReport
from judgemeter.position import PositionBiasResult


@dataclass
class StabilityBiasCheck:
    """Whether high run-to-run stability is hiding a position bias.

    ``stability`` is the mean agreement across repeated runs. ``bias`` is how far
    the first-position win rate sits from what an order-blind judge would get.
    The judge is flagged when it is very stable but clearly biased: repeating
    itself is then not evidence that it is reliable.
    """

    stability: float
    bias: float
    stability_threshold: float
    bias_threshold: float

    @property
    def flagged(self) -> bool:
        return self.stability > self.stability_threshold and self.bias > self.bias_threshold

    @property
    def message(self) -> str:
        if self.flagged:
            return (
                "Very stable but position-biased: the judge repeats itself, but its pick "
                "depends on the order of the answers. Do not treat its stability as reliability."
            )
        return "No stability-versus-bias conflict found."

    def to_dict(self) -> Dict[str, object]:
        return {
            "stability": self.stability,
            "bias": self.bias,
            "stability_threshold": self.stability_threshold,
            "bias_threshold": self.bias_threshold,
            "flagged": self.flagged,
        }


def stability_bias_check(
    position: PositionBiasResult,
    consistency: ConsistencyReport,
    *,
    stability_threshold: float = 0.95,
    bias_threshold: float = 0.10,
) -> StabilityBiasCheck:
    """Flag a judge that is highly self-consistent but biased by answer order.

    The defaults (0.95 and 0.10) follow the thresholds suggested in Norman, Rivera
    and Hughes (2026), "Reliability without Validity" (arXiv:2606.19544). That paper
    measures test-retest reliability with its own statistic; here stability is the
    mean agreement across repeated runs, so treat the result as a close proxy, not an
    exact replication.
    """
    bias = abs(position.first_position_win_rate - position.expected_first_position_rate)
    return StabilityBiasCheck(
        stability=consistency.agreement,
        bias=bias,
        stability_threshold=stability_threshold,
        bias_threshold=bias_threshold,
    )
