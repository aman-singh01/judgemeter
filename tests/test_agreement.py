import math
import random

import pytest

from judgemeter import (
    agreement,
    cohen_kappa,
    confusion_matrix,
    interpret_kappa,
    label_distribution,
    percent_agreement,
)

sklearn_metrics = pytest.importorskip("sklearn.metrics")


def test_perfect_agreement():
    labels = ["pass", "fail", "pass", "fail"]
    assert cohen_kappa(labels, labels) == 1.0
    assert percent_agreement(labels, labels) == 1.0


def test_textbook_example():
    # 50 items, two raters: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no.
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert percent_agreement(a, b) == pytest.approx(0.7)
    assert cohen_kappa(a, b) == pytest.approx(0.4)


@pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
@pytest.mark.parametrize("seed", range(5))
def test_matches_scikit_learn(weights, seed):
    rng = random.Random(seed)
    scale = [1, 2, 3, 4, 5]
    human = [rng.choice(scale) for _ in range(200)]
    judge = [h if rng.random() < 0.6 else rng.choice(scale) for h in human]
    expected = sklearn_metrics.cohen_kappa_score(judge, human, weights=weights)
    assert cohen_kappa(judge, human, weights=weights) == pytest.approx(expected)


def test_label_order_controls_weighting():
    order = ["bad", "ok", "good"]
    judge = ["bad", "ok", "good", "good", "ok"]
    human = ["ok", "ok", "good", "bad", "good"]
    expected = sklearn_metrics.cohen_kappa_score(
        [order.index(x) for x in judge],
        [order.index(x) for x in human],
        weights="linear",
    )
    assert cohen_kappa(judge, human, labels=order, weights="linear") == pytest.approx(expected)


def test_single_shared_label_is_undefined():
    assert math.isnan(cohen_kappa(["a", "a"], ["a", "a"]))
    assert interpret_kappa(math.nan) == "undefined"


def test_constant_human_labels_warn_that_kappa_is_zero():
    judge = ["pass"] * 8 + ["fail"] * 2
    result = agreement(judge, ["pass"] * 10)
    assert result.kappa == 0.0
    assert result.percent_agreement == pytest.approx(0.8)
    assert len(result.warnings) == 1
    assert "human" in result.warnings[0] and "by construction" in result.warnings[0]
    assert result.to_dict()["warnings"] == result.warnings


def test_constant_judge_labels_warn_that_kappa_is_zero():
    result = agreement(["pass"] * 10, ["pass"] * 7 + ["fail"] * 3)
    assert result.kappa == 0.0
    assert len(result.warnings) == 1
    assert "judge" in result.warnings[0]


def test_no_warning_when_both_raters_vary_or_kappa_is_undefined():
    assert agreement(["a", "b", "a", "b"], ["a", "b", "b", "b"]).warnings == []
    undefined = agreement(["a", "a"], ["a", "a"])
    assert math.isnan(undefined.kappa)
    assert undefined.warnings == []


def test_warning_reaches_the_markdown_report_and_the_command_line(tmp_path, capsys):
    from judgemeter import ReliabilityReport
    from judgemeter.cli import main

    result = agreement(["pass"] * 8 + ["fail"] * 2, ["pass"] * 10)
    assert "> **Note:** Every human label" in ReliabilityReport("j", agreement=result).to_markdown()

    path = tmp_path / "labels.csv"
    rows = ["id,judge_label,human_label"] + [
        f"{i},{'pass' if i < 8 else 'fail'},pass" for i in range(10)
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert (
        main(
            [
                "agreement",
                str(path),
                "--judge",
                "judge_label",
                "--human",
                "human_label",
                "--bootstrap",
                "0",
            ]
        )
        == 0
    )
    assert "Note: Every human label" in capsys.readouterr().out


def test_worse_than_chance_is_negative():
    assert cohen_kappa(["a", "b", "a", "b"], ["b", "a", "b", "a"]) == pytest.approx(-1.0)


def test_confusion_matrix_rows_are_first_rater():
    labels, matrix = confusion_matrix(["a", "a", "b"], ["a", "b", "b"])
    assert labels == ["a", "b"]
    assert matrix == [[1, 1], [0, 1]]


def test_agreement_result_and_bootstrap_interval():
    rng = random.Random(1)
    human = [rng.choice(["pass", "fail"]) for _ in range(300)]
    judge = [h if rng.random() < 0.85 else rng.choice(["pass", "fail"]) for h in human]

    result = agreement(judge, human, bootstrap=500, seed=3)

    assert result.n == 300
    assert result.kappa_ci is not None
    lo, hi = result.kappa_ci
    assert lo <= result.kappa <= hi
    assert result.confidence == 0.95
    assert result.disagreements == [i for i in range(300) if judge[i] != human[i]]
    assert result.to_dict()["interpretation"] == result.interpretation


def test_bootstrap_is_reproducible_with_seed():
    a = ["x", "y", "x", "x", "y", "y", "x", "y"]
    b = ["x", "y", "y", "x", "y", "x", "x", "y"]
    assert (
        agreement(a, b, bootstrap=200, seed=7).kappa_ci
        == agreement(a, b, bootstrap=200, seed=7).kappa_ci
    )


@pytest.mark.parametrize(
    ("kappa", "words"),
    [
        (-0.1, "poor"),
        (0.1, "slight"),
        (0.3, "fair"),
        (0.5, "moderate"),
        (0.7, "substantial"),
        (0.9, "almost perfect"),
    ],
)
def test_interpretation(kappa, words):
    assert interpret_kappa(kappa) == words


def test_input_validation():
    with pytest.raises(ValueError, match="same length"):
        cohen_kappa(["a"], ["a", "b"])
    with pytest.raises(ValueError, match="empty"):
        cohen_kappa([], [])
    with pytest.raises(ValueError, match="weights"):
        cohen_kappa(["a"], ["a"], weights="cubic")
    with pytest.raises(ValueError, match="not listed"):
        cohen_kappa(["a", "c"], ["a", "a"], labels=["a", "b"])
    with pytest.raises(ValueError, match="duplicates"):
        cohen_kappa(["a"], ["a"], labels=["a", "a"])


def test_label_distribution():
    assert label_distribution(["a", "a", "b", "a"]) == {"a": 0.75, "b": 0.25}
