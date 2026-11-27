"""Self-consistency: does the judge give the same answer when asked again?"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, Hashable, Iterable, List, TypeVar

T = TypeVar("T")


@dataclass
class ConsistencyResult:
    """Repeated answers from the judge for one item."""

    answers: List[Hashable]
    majority: Hashable
    agreement: float
    entropy: float

    @property
    def stable(self) -> bool:
        return self.agreement == 1.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "answers": [str(a) for a in self.answers],
            "majority": str(self.majority),
            "agreement": self.agreement,
            "entropy": self.entropy,
        }


def _summarise(answers: List[Hashable]) -> ConsistencyResult:
    counts = Counter(answers)
    top = max(counts.values())
    majority = next(a for a in answers if counts[a] == top)
    n = len(answers)
    k = len(counts)
    if k == 1:
        entropy = 0.0
    else:
        h = -sum((c / n) * math.log(c / n) for c in counts.values())
        # Normalised to [0, 1]: 1 means answers split evenly across the
        # distinct answers seen.
        entropy = h / math.log(k)
    return ConsistencyResult(answers=answers, majority=majority, agreement=top / n, entropy=entropy)


def self_consistency(judge: Callable[[], Hashable], runs: int = 5) -> ConsistencyResult:
    """Call ``judge`` ``runs`` times and measure how often it repeats itself.

    ``agreement`` is the share of runs matching the most common answer.
    ``entropy`` is 0 when every run agrees and 1 when answers are spread as
    evenly as possible.
    """
    if runs < 2:
        raise ValueError("runs must be at least 2.")
    return _summarise([judge() for _ in range(runs)])


@dataclass
class ConsistencyReport:
    """Self-consistency across many items."""

    items: List[ConsistencyResult] = field(default_factory=list)

    @property
    def agreement(self) -> float:
        return sum(r.agreement for r in self.items) / len(self.items)

    @property
    def stable_share(self) -> float:
        return sum(1 for r in self.items if r.stable) / len(self.items)

    @property
    def unstable_items(self) -> List[int]:
        return [i for i, r in enumerate(self.items) if not r.stable]

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_items": len(self.items),
            "agreement": self.agreement,
            "stable_share": self.stable_share,
            "unstable_items": self.unstable_items,
        }


def self_consistency_many(
    judge: Callable[[T], Hashable], items: Iterable[T], runs: int = 5
) -> ConsistencyReport:
    """Run :func:`self_consistency` for every item, calling ``judge(item)``."""
    if runs < 2:
        raise ValueError("runs must be at least 2.")
    results = [_summarise([judge(item) for _ in range(runs)]) for item in items]
    if not results:
        raise ValueError("items must not be empty.")
    return ConsistencyReport(items=results)
