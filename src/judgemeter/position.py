"""Position bias: does the judge's pick depend on the order candidates are shown in?"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Sequence, TypeVar

T = TypeVar("T")

#: A pairwise / n-way judge. It receives the candidates in the order they
#: should be shown and returns the index (in that order) of the one it picks.
ChoiceJudge = Callable[[Sequence[T]], int]


def rotations(n: int) -> List[List[int]]:
    """Cyclic rotations of ``range(n)``: each position is held once by every item."""
    base = list(range(n))
    return [base[i:] + base[:i] for i in range(n)]


@dataclass
class PositionResult:
    """Outcome for one set of candidates shown in every rotation."""

    orders: List[List[int]]
    winners: List[int]
    winner: int
    consistency: float
    first_position_wins: int

    @property
    def consistent(self) -> bool:
        return self.consistency == 1.0

    @property
    def first_position_win_rate(self) -> float:
        return self.first_position_wins / len(self.orders)

    def to_dict(self) -> Dict[str, object]:
        return {
            "orders": self.orders,
            "winners": self.winners,
            "winner": self.winner,
            "consistency": self.consistency,
            "first_position_win_rate": self.first_position_win_rate,
        }


def position_consistency(judge: ChoiceJudge, candidates: Sequence[T]) -> PositionResult:
    """Ask ``judge`` to pick from ``candidates`` once per cyclic ordering.

    Winners are reported as indexes into the original ``candidates`` list, so
    they can be compared across orderings.
    """
    n = len(candidates)
    if n < 2:
        raise ValueError("Need at least 2 candidates to test ordering.")

    orders = rotations(n)
    winners: List[int] = []
    for order in orders:
        shown = [candidates[i] for i in order]
        pick = judge(shown)
        if not isinstance(pick, int) or isinstance(pick, bool) or not 0 <= pick < n:
            raise ValueError(f"Judge must return an index between 0 and {n - 1}, got {pick!r}.")
        winners.append(order[pick])

    counts = Counter(winners)
    top = max(counts.values())
    winner = next(w for w in winners if counts[w] == top)
    first = sum(1 for order, w in zip(orders, winners, strict=True) if w == order[0])
    return PositionResult(
        orders=orders,
        winners=winners,
        winner=winner,
        consistency=top / len(orders),
        first_position_wins=first,
    )


def _binomial_two_sided(k: int, n: int, p: float) -> float:
    """Exact two-sided binomial test p-value (sum of outcomes no likelier than k).

    Probabilities are computed in log space, so it stays finite for any ``n``
    (the plain ``comb(n, i) * p**i`` form overflows a float past about 1,000).
    """
    if n == 0:
        return 1.0
    if p <= 0 or p >= 1:
        # Chance is 0 or 1 (e.g. one candidate): the only possible outcome is certain.
        return 1.0 if k == (0 if p <= 0 else n) else 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    log_n_fact = math.lgamma(n + 1)
    log_pmf = [
        log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        for i in range(n + 1)
    ]
    observed = log_pmf[k]
    return min(1.0, sum(math.exp(x) for x in log_pmf if x <= observed + 1e-9))


@dataclass
class PositionBiasResult:
    """Position bias across many sets of candidates."""

    items: List[PositionResult] = field(default_factory=list)

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def n_comparisons(self) -> int:
        return sum(len(r.orders) for r in self.items)

    @property
    def consistency(self) -> float:
        """Mean per-item consistency."""
        return sum(r.consistency for r in self.items) / self.n_items

    @property
    def consistent_share(self) -> float:
        """Share of items where every ordering picked the same winner."""
        return sum(1 for r in self.items if r.consistent) / self.n_items

    @property
    def first_position_win_rate(self) -> float:
        return sum(r.first_position_wins for r in self.items) / self.n_comparisons

    @property
    def expected_first_position_rate(self) -> float:
        """What an order-blind judge would get, averaged over item sizes."""
        # Each item contributes one expected first-position win (1/n chance
        # in each of its n orderings).
        return self.n_items / self.n_comparisons

    @property
    def p_value(self) -> float:
        """Two-sided exact binomial test of first-position wins against chance.

        Only valid as a test when every item has the same number of candidates;
        otherwise ``nan`` is returned.
        """
        sizes = {len(r.orders) for r in self.items}
        if len(sizes) != 1:
            return math.nan
        size = sizes.pop()
        wins = sum(r.first_position_wins for r in self.items)
        return _binomial_two_sided(wins, self.n_comparisons, 1 / size)

    def to_dict(self) -> Dict[str, object]:
        p = self.p_value
        return {
            "n_items": self.n_items,
            "n_comparisons": self.n_comparisons,
            "consistency": self.consistency,
            "consistent_share": self.consistent_share,
            "first_position_win_rate": self.first_position_win_rate,
            "expected_first_position_rate": self.expected_first_position_rate,
            "p_value": None if math.isnan(p) else p,
        }


def position_bias(judge: ChoiceJudge, items: Iterable[Sequence[T]]) -> PositionBiasResult:
    """Run :func:`position_consistency` over many sets of candidates."""
    results = [position_consistency(judge, candidates) for candidates in items]
    if not results:
        raise ValueError("items must not be empty.")
    return PositionBiasResult(items=results)
