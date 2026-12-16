"""Agreement between an LLM judge's labels and human labels."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

Label = Hashable

_WEIGHTS = (None, "linear", "quadratic")


def _check_pair(a: Sequence[Label], b: Sequence[Label]) -> None:
    if len(a) != len(b):
        raise ValueError(f"Both label lists must be the same length (got {len(a)} and {len(b)}).")
    if len(a) == 0:
        raise ValueError("Label lists must not be empty.")


def _resolve_labels(
    a: Sequence[Label], b: Sequence[Label], labels: Optional[Sequence[Label]]
) -> List[Label]:
    if labels is not None:
        resolved = list(labels)
        if len(set(resolved)) != len(resolved):
            raise ValueError("labels must not contain duplicates.")
        unknown = (set(a) | set(b)) - set(resolved)
        if unknown:
            raise ValueError(f"Found labels not listed in `labels`: {sorted(map(str, unknown))}")
        return resolved
    seen = set(a) | set(b)
    try:
        return sorted(seen)  # type: ignore[type-var]
    except TypeError:
        # Mixed types that can't be ordered: keep first-seen order.
        ordered: List[Label] = []
        for x in list(a) + list(b):
            if x not in ordered:
                ordered.append(x)
        return ordered


def percent_agreement(a: Sequence[Label], b: Sequence[Label]) -> float:
    """Share of items where both raters gave the same label."""
    _check_pair(a, b)
    return sum(1 for x, y in zip(a, b, strict=True) if x == y) / len(a)


def confusion_matrix(
    a: Sequence[Label],
    b: Sequence[Label],
    labels: Optional[Sequence[Label]] = None,
) -> Tuple[List[Label], List[List[int]]]:
    """Counts of (a label, b label) pairs. Rows are ``a``, columns are ``b``."""
    _check_pair(a, b)
    resolved = _resolve_labels(a, b, labels)
    index = {label: i for i, label in enumerate(resolved)}
    matrix = [[0] * len(resolved) for _ in resolved]
    for x, y in zip(a, b, strict=True):
        matrix[index[x]][index[y]] += 1
    return resolved, matrix


def cohen_kappa(
    a: Sequence[Label],
    b: Sequence[Label],
    *,
    labels: Optional[Sequence[Label]] = None,
    weights: Optional[str] = None,
) -> float:
    """Cohen's kappa between two raters.

    ``weights`` can be ``None`` (nominal labels), ``"linear"`` or
    ``"quadratic"`` (ordinal labels; the order comes from ``labels``, or sorted
    order if ``labels`` is not given).

    Returns ``nan`` when kappa is undefined, i.e. both raters used one and the
    same label for every item, so chance agreement is already 1.
    """
    if weights not in _WEIGHTS:
        raise ValueError(f"weights must be one of {_WEIGHTS}, got {weights!r}.")
    resolved, matrix = confusion_matrix(a, b, labels)
    k = len(resolved)
    n = len(a)

    row = [sum(r) for r in matrix]
    col = [sum(matrix[i][j] for i in range(k)) for j in range(k)]

    def w(i: int, j: int) -> float:
        if weights is None:
            return 0.0 if i == j else 1.0
        if k == 1:
            return 0.0
        d = abs(i - j) / (k - 1)
        return d if weights == "linear" else d * d

    observed = sum(w(i, j) * matrix[i][j] for i in range(k) for j in range(k)) / n
    expected = sum(w(i, j) * row[i] * col[j] for i in range(k) for j in range(k)) / n / n
    if expected == 0:
        return math.nan
    return 1.0 - observed / expected


def interpret_kappa(kappa: float) -> str:
    """Landis & Koch (1977) wording for a kappa value."""
    if math.isnan(kappa):
        return "undefined"
    if kappa < 0:
        return "poor"
    if kappa <= 0.20:
        return "slight"
    if kappa <= 0.40:
        return "fair"
    if kappa <= 0.60:
        return "moderate"
    if kappa <= 0.80:
        return "substantial"
    return "almost perfect"


@dataclass
class AgreementResult:
    """Judge vs human agreement on one set of items."""

    n: int
    labels: List[Label]
    percent_agreement: float
    kappa: float
    weights: Optional[str]
    confusion: List[List[int]]
    kappa_ci: Optional[Tuple[float, float]] = None
    confidence: Optional[float] = None
    disagreements: List[int] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def interpretation(self) -> str:
        return interpret_kappa(self.kappa)

    def to_dict(self) -> Dict[str, object]:
        return {
            "n": self.n,
            "labels": [str(x) for x in self.labels],
            "percent_agreement": self.percent_agreement,
            "kappa": None if math.isnan(self.kappa) else self.kappa,
            "kappa_ci": list(self.kappa_ci) if self.kappa_ci else None,
            "confidence": self.confidence,
            "weights": self.weights,
            "interpretation": self.interpretation,
            "confusion": self.confusion,
            "disagreements": self.disagreements,
            "warnings": self.warnings,
        }


def _single_class_warnings(
    judge_labels: Sequence[Label], human_labels: Sequence[Label], kappa: float
) -> List[str]:
    """Explain a kappa of 0 that comes from one rater never varying.

    If either rater gives the same label on every item, chance agreement equals
    observed agreement, so kappa is 0 however accurate the judge is. Kappa is
    undefined (nan) when both raters use the same single label, which is
    reported as such already, so no warning is added then.
    """
    if math.isnan(kappa):
        return []
    notes: List[str] = []
    for who, labels in (("human", human_labels), ("judge", judge_labels)):
        distinct = set(labels)
        if len(distinct) == 1:
            (only,) = distinct
            notes.append(
                f"Every {who} label is {only!r}, so kappa is 0 by construction however "
                "accurate the judge is. Read percent agreement instead."
            )
    return notes


def agreement(
    judge_labels: Sequence[Label],
    human_labels: Sequence[Label],
    *,
    labels: Optional[Sequence[Label]] = None,
    weights: Optional[str] = None,
    bootstrap: int = 0,
    confidence: float = 0.95,
    seed: Optional[int] = 0,
) -> AgreementResult:
    """Compare an LLM judge's labels with human labels for the same items.

    Set ``bootstrap`` (e.g. ``1000``) to get a percentile confidence interval
    for kappa, resampling items with replacement.
    """
    _check_pair(judge_labels, human_labels)
    if bootstrap < 0:
        raise ValueError("bootstrap must be 0 or a positive number of resamples.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")

    resolved, matrix = confusion_matrix(judge_labels, human_labels, labels)
    kappa = cohen_kappa(judge_labels, human_labels, labels=resolved, weights=weights)

    ci = None
    if bootstrap:
        rng = random.Random(seed)
        n = len(judge_labels)
        samples: List[float] = []
        for _ in range(bootstrap):
            idx = [rng.randrange(n) for _ in range(n)]
            value = cohen_kappa(
                [judge_labels[i] for i in idx],
                [human_labels[i] for i in idx],
                labels=resolved,
                weights=weights,
            )
            if not math.isnan(value):
                samples.append(value)
        if samples:
            samples.sort()
            alpha = (1 - confidence) / 2
            lo = samples[int(alpha * (len(samples) - 1))]
            hi = samples[int(math.ceil((1 - alpha) * (len(samples) - 1)))]
            ci = (lo, hi)

    return AgreementResult(
        n=len(judge_labels),
        labels=resolved,
        percent_agreement=percent_agreement(judge_labels, human_labels),
        kappa=kappa,
        weights=weights,
        confusion=matrix,
        kappa_ci=ci,
        confidence=confidence if ci else None,
        disagreements=[
            i for i, (x, y) in enumerate(zip(judge_labels, human_labels, strict=True)) if x != y
        ],
        warnings=_single_class_warnings(judge_labels, human_labels, kappa),
    )


def label_distribution(labels: Sequence[Label]) -> Dict[Label, float]:
    """Share of each label, useful for spotting a judge that over-uses one."""
    counts = Counter(labels)
    total = len(labels)
    return {label: count / total for label, count in counts.items()}
