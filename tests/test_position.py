import math

import pytest

from judgemeter import position_bias, position_consistency, rotations
from judgemeter.position import _binomial_two_sided


def quality_judge(candidates):
    """Picks the highest-scoring candidate wherever it is shown."""
    return max(range(len(candidates)), key=lambda i: candidates[i])


def first_judge(candidates):
    return 0


def last_judge(candidates):
    return len(candidates) - 1


def test_rotations_put_every_item_in_every_position():
    orders = rotations(3)
    assert orders == [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    for position in range(3):
        assert sorted(order[position] for order in orders) == [0, 1, 2]


def test_order_blind_judge_is_consistent():
    result = position_consistency(quality_judge, [3, 9])
    assert result.winner == 1
    assert result.consistent
    assert result.consistency == 1.0
    assert result.first_position_win_rate == 0.5


def test_first_position_judge_is_caught():
    result = position_consistency(first_judge, ["a", "b", "c"])
    assert result.consistency == pytest.approx(1 / 3)
    assert result.first_position_win_rate == 1.0
    assert sorted(result.winners) == [0, 1, 2]


def test_winners_are_indexes_into_original_list():
    result = position_consistency(last_judge, ["a", "b"])
    # orders: [0, 1] -> last shown is 1; [1, 0] -> last shown is 0
    assert result.winners == [1, 0]
    assert result.winner == 1  # tie goes to the earliest winner


def test_bad_judge_output_is_rejected():
    with pytest.raises(ValueError, match="index"):
        position_consistency(lambda c: 5, ["a", "b"])
    with pytest.raises(ValueError, match="index"):
        position_consistency(lambda c: True, ["a", "b"])
    with pytest.raises(ValueError, match="at least 2"):
        position_consistency(quality_judge, [1])


def test_bias_over_a_dataset():
    pairs = [[1, 2], [5, 3], [7, 8], [4, 0]]

    fair = position_bias(quality_judge, pairs)
    assert fair.consistency == 1.0
    assert fair.consistent_share == 1.0
    assert fair.first_position_win_rate == 0.5
    assert fair.expected_first_position_rate == 0.5
    assert fair.p_value == pytest.approx(1.0)

    biased = position_bias(first_judge, pairs)
    assert biased.consistency == 0.5
    assert biased.consistent_share == 0.0
    assert biased.first_position_win_rate == 1.0
    assert biased.p_value == pytest.approx(2 * 0.5**8)


def test_mixed_sizes_have_no_p_value():
    result = position_bias(first_judge, [["a", "b"], ["a", "b", "c"]])
    assert math.isnan(result.p_value)
    assert result.expected_first_position_rate == pytest.approx(2 / 5)
    assert result.to_dict()["p_value"] is None


def test_binomial_matches_known_values():
    assert _binomial_two_sided(5, 10, 0.5) == pytest.approx(1.0)
    assert _binomial_two_sided(10, 10, 0.5) == pytest.approx(2 / 1024)
    assert _binomial_two_sided(0, 0, 0.5) == 1.0


def test_empty_dataset_rejected():
    with pytest.raises(ValueError):
        position_bias(quality_judge, [])


def test_binomial_p_value_stays_finite_for_large_samples():
    for n in (1100, 5000, 20000):
        p = _binomial_two_sided(n // 2 + n // 20, n, 0.5)
        assert 0.0 <= p <= 1.0
    assert _binomial_two_sided(5000, 10000, 0.5) == pytest.approx(1.0, rel=1e-9)


def test_binomial_p_value_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    cases = [
        (10, 3, 0.5),
        (200, 117, 0.5),
        (1000, 560, 0.5),
        (3000, 1050, 1 / 3),
        (4800, 2600, 0.5),
    ]
    for n, k, p in cases:
        assert _binomial_two_sided(k, n, p) == pytest.approx(
            scipy_stats.binomtest(k, n, p).pvalue, rel=1e-6
        )


def test_binomial_p_value_with_certain_chance_level():
    assert _binomial_two_sided(3, 3, 1.0) == 1.0
    assert _binomial_two_sided(2, 3, 1.0) == 0.0
