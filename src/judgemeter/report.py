"""One summary of how far an LLM judge can be trusted."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

from judgemeter.agreement import AgreementResult
from judgemeter.consistency import ConsistencyReport
from judgemeter.position import PositionBiasResult
from judgemeter.protocol import StabilityBiasCheck, stability_bias_check


def _pct(x: float) -> str:
    return f"{x:.1%}"


def _num(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{x:.3f}"


def _pvalue(x: float) -> str:
    if math.isnan(x):
        return "n/a (items have different numbers of candidates)"
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


@dataclass
class ReliabilityReport:
    """Collects any of the three checks into one report."""

    judge_name: str = "judge"
    agreement: Optional[AgreementResult] = None
    position: Optional[PositionBiasResult] = None
    consistency: Optional[ConsistencyReport] = None

    @property
    def stability_bias(self) -> Optional[StabilityBiasCheck]:
        """Set when both position bias and self-consistency were measured."""
        if self.position and self.consistency:
            return stability_bias_check(self.position, self.consistency)
        return None

    def to_dict(self) -> Dict[str, object]:
        check = self.stability_bias
        return {
            "judge": self.judge_name,
            "agreement": self.agreement.to_dict() if self.agreement else None,
            "position": self.position.to_dict() if self.position else None,
            "consistency": self.consistency.to_dict() if self.consistency else None,
            "stability_bias": check.to_dict() if check else None,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def to_markdown(self) -> str:
        lines: List[str] = [f"## Judge reliability: {self.judge_name}", ""]

        if self.agreement:
            a = self.agreement
            kappa = _num(a.kappa)
            if a.kappa_ci:
                lo, hi = a.kappa_ci
                kappa += f" ({a.confidence:.0%} CI {lo:.3f} to {hi:.3f})"
            kind = f"{a.weights} weighted " if a.weights else ""
            lines += [
                "### Agreement with human labels",
                "",
                "| Metric | Value |",
                "| --- | --- |",
                f"| Items | {a.n} |",
                f"| Percent agreement | {_pct(a.percent_agreement)} |",
                f"| {kind}Cohen's kappa | {kappa} |",
                f"| Interpretation | {a.interpretation} |",
                "",
            ]
            lines += [f"> **Note:** {warning}" for warning in a.warnings]
            if a.warnings:
                lines.append("")

        if self.position:
            p = self.position
            pval = p.p_value
            lines += [
                "### Position bias",
                "",
                "| Metric | Value |",
                "| --- | --- |",
                f"| Items | {p.n_items} ({p.n_comparisons} comparisons) |",
                f"| Mean consistency across orderings | {_pct(p.consistency)} |",
                f"| Items with the same winner in every ordering | {_pct(p.consistent_share)} |",
                f"| First-position win rate | {_pct(p.first_position_win_rate)} "
                f"(chance: {_pct(p.expected_first_position_rate)}) |",
                f"| p-value vs chance | {_pvalue(pval)} |",
                "",
            ]

        if self.consistency:
            c = self.consistency
            lines += [
                "### Self-consistency",
                "",
                "| Metric | Value |",
                "| --- | --- |",
                f"| Items | {len(c.items)} |",
                f"| Mean agreement across repeated runs | {_pct(c.agreement)} |",
                f"| Items with identical answers every run | {_pct(c.stable_share)} |",
                "",
            ]

        check = self.stability_bias
        if check:
            lines += [
                "### Stability versus position bias",
                "",
                "| Metric | Value |",
                "| --- | --- |",
                f"| Stability (mean agreement across runs) | {_pct(check.stability)} |",
                f"| Position bias (first-position rate minus chance) | {_pct(check.bias)} |",
                f"| Result | {check.message} |",
                "",
            ]

        if len(lines) == 2:
            lines.append("No checks were run.")
        return "\n".join(lines).rstrip() + "\n"
