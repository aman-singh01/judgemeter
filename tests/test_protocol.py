import math

import pytest

from judgemeter import (
    ReliabilityReport,
    position_bias,
    self_consistency_many,
    stability_bias_check,
)


def _biased_position():
    # Always picks the first-shown answer: first-position win rate 1.0, chance 0.5.
    return position_bias(lambda shown: 0, [["a", "b"]] * 20)


def _fair_position():
    # Picks by content, so the winner never depends on order.
    return position_bias(lambda shown: shown.index("a"), [["a", "b"]] * 20)


def _stable():
    return self_consistency_many(lambda item: "pass", range(10), runs=5)


def _unstable():
    answers = iter(["pass", "fail"] * 100)
    return self_consistency_many(lambda item: next(answers), range(10), runs=4)


def test_flags_stable_but_biased_judge():
    check = stability_bias_check(_biased_position(), _stable())
    assert check.stability == 1.0
    assert math.isclose(check.bias, 0.5)
    assert check.flagged
    assert "position-biased" in check.message


def test_unbiased_stable_judge_is_not_flagged():
    check = stability_bias_check(_fair_position(), _stable())
    assert check.bias == 0
    assert not check.flagged


def test_unstable_judge_is_not_flagged_even_if_biased():
    check = stability_bias_check(_biased_position(), _unstable())
    assert check.stability < 0.95
    assert not check.flagged


def test_thresholds_are_strict_and_configurable():
    pos, con = _biased_position(), _stable()
    assert not stability_bias_check(pos, con, bias_threshold=0.5).flagged
    assert stability_bias_check(pos, con, bias_threshold=0.49).flagged
    assert not stability_bias_check(pos, con, stability_threshold=1.0).flagged


def test_report_includes_check_only_when_both_measured():
    both = ReliabilityReport(position=_biased_position(), consistency=_stable())
    assert both.stability_bias is not None
    assert "Stability versus position bias" in both.to_markdown()
    assert both.to_dict()["stability_bias"]["flagged"] is True

    only_position = ReliabilityReport(position=_biased_position())
    assert only_position.stability_bias is None
    assert only_position.to_dict()["stability_bias"] is None
    assert "Stability versus position bias" not in only_position.to_markdown()


@pytest.mark.parametrize("n", [2])
def test_expected_rate_used_for_bias(n):
    check = stability_bias_check(_biased_position(), _stable())
    assert check.bias == pytest.approx(1.0 - 1 / n)
