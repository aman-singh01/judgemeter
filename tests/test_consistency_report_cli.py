import itertools
import json

import pytest

from judgemeter import (
    ReliabilityReport,
    agreement,
    position_bias,
    self_consistency,
    self_consistency_many,
)
from judgemeter.cli import main


def test_stable_judge():
    result = self_consistency(lambda: "pass", runs=4)
    assert result.stable
    assert result.agreement == 1.0
    assert result.entropy == 0.0


def test_flip_flopping_judge():
    answers = itertools.cycle(["pass", "fail"])
    result = self_consistency(lambda: next(answers), runs=4)
    assert result.agreement == 0.5
    assert result.entropy == pytest.approx(1.0)
    assert result.majority == "pass"


def test_consistency_over_items():
    calls = {"a": itertools.cycle(["x"]), "b": itertools.cycle(["x", "y", "x"])}
    report = self_consistency_many(lambda item: next(calls[item]), ["a", "b"], runs=3)
    assert report.stable_share == 0.5
    assert report.unstable_items == [1]
    assert report.agreement == pytest.approx((1 + 2 / 3) / 2)


def test_consistency_validation():
    with pytest.raises(ValueError):
        self_consistency(lambda: 1, runs=1)
    with pytest.raises(ValueError):
        self_consistency_many(lambda x: x, [], runs=3)


def test_report_markdown_and_json():
    report = ReliabilityReport(
        judge_name="gpt-judge",
        agreement=agreement(["a", "b", "a", "b"], ["a", "b", "b", "b"]),
        position=position_bias(lambda c: 0, [[1, 2], [3, 4]]),
        consistency=self_consistency_many(lambda x: x, [1, 2], runs=2),
    )
    md = report.to_markdown()
    assert "## Judge reliability: gpt-judge" in md
    assert "Cohen's kappa" in md
    assert "First-position win rate | 100.0% (chance: 50.0%)" in md
    assert "Self-consistency" in md
    data = json.loads(report.to_json())
    assert data["judge"] == "gpt-judge"
    assert data["position"]["first_position_win_rate"] == 1.0


def test_empty_report():
    assert "No checks were run." in ReliabilityReport().to_markdown()


@pytest.fixture
def labels_csv(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text(
        "id,judge,human\n1,pass,pass\n2,fail,fail\n3,pass,fail\n4,fail,fail\n5,,pass\n",
        encoding="utf-8",
    )
    return path


def test_cli_text(labels_csv, capsys):
    code = main(
        ["agreement", str(labels_csv), "--judge", "judge", "--human", "human", "--bootstrap", "0"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Items:             4 (1 skipped)" in out
    assert "Percent agreement: 75.0%" in out
    assert "Cohen's kappa:     0.500 (moderate)" in out


def test_cli_json_and_min_kappa(labels_csv, capsys):
    code = main(
        [
            "agreement",
            str(labels_csv),
            "--judge",
            "judge",
            "--human",
            "human",
            "--format",
            "json",
            "--bootstrap",
            "0",
            "--min-kappa",
            "0.8",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert json.loads(captured.out)["agreement"]["kappa"] == pytest.approx(0.5)
    assert "below the required 0.8" in captured.err


def test_cli_missing_column(labels_csv):
    with pytest.raises(SystemExit, match="Column"):
        main(["agreement", str(labels_csv), "--judge", "nope", "--human", "human"])
