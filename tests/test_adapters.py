import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from judgemeter import agreement
from judgemeter.adapters import (
    JudgeRecord,
    align,
    bin_labeler,
    deepeval_metric_names,
    from_deepeval,
    load_promptfoo,
    threshold_labeler,
)
from judgemeter.cli import main

FIXTURES = Path(__file__).parent / "fixtures"
PROMPTFOO = FIXTURES / "promptfoo_results.json"
DEEPEVAL = FIXTURES / "deepeval_test_run.json"


def _write_human(tmp_path, rows, header="id,label"):
    path = tmp_path / "human.csv"
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------ promptfoo


def test_load_promptfoo__overall_verdicts_keyed_by_description():
    records = load_promptfoo(PROMPTFOO)

    assert [(r.id, r.label) for r in records] == [
        ("capital-france", "pass"),
        ("hamlet", "fail"),
        ("boiling-point", "pass"),
        ("largest-planet", "fail"),
    ]
    assert records[1].output == "Answer: Charles Dickens wrote Hamlet"
    assert records[1].score == pytest.approx(0.5)


def test_load_promptfoo__single_assertion_by_metric_name():
    concise = load_promptfoo(PROMPTFOO, assertion="concise")

    assert all(r.passed for r in concise)
    assert all(r.score == 1 for r in concise)


def test_load_promptfoo__assertion_by_type_and_id_var():
    records = load_promptfoo(PROMPTFOO, assertion="icontains", id_var="id")

    assert [(r.id, r.passed) for r in records] == [
        ("q1", True),
        ("q2", False),
        ("q3", True),
        ("q4", False),
    ]


def test_load_promptfoo__unknown_assertion__no_verdict():
    records = load_promptfoo(PROMPTFOO, assertion="does-not-exist")

    assert all(r.passed is None and r.label is None for r in records)


def test_load_promptfoo__accepts_parsed_json_and_filters_prompt():
    data = json.loads(PROMPTFOO.read_text(encoding="utf-8"))

    assert len(load_promptfoo(data, prompt_idx=0)) == 4
    assert load_promptfoo(data, prompt_idx=1) == []


def test_load_promptfoo__repeated_ids__clear_error():
    data = json.loads(PROMPTFOO.read_text(encoding="utf-8"))
    extra = copy.deepcopy(data["results"]["results"][0])
    extra["promptIdx"] = 1
    data["results"]["results"].append(extra)

    with pytest.raises(ValueError, match="prompt_idx or provider"):
        load_promptfoo(data)
    assert len(load_promptfoo(data, prompt_idx=1)) == 1


def test_load_promptfoo__missing_id_var__error():
    with pytest.raises(ValueError, match="nope"):
        load_promptfoo(PROMPTFOO, id_var="nope")


def test_load_promptfoo__not_a_results_file__error():
    with pytest.raises(ValueError, match="promptfoo results"):
        load_promptfoo({"something": "else"})


# ------------------------------------------------------------------- DeepEval


def test_from_deepeval__saved_run_file():
    records = from_deepeval(DEEPEVAL, "Correctness [GEval]")

    assert [(r.id, r.label, r.score) for r in records] == [
        ("q1", "pass", 0.95),
        ("q2", "fail", 0.10),
        ("q3", "pass", 0.62),
        ("q4", "pass", 0.55),
    ]
    assert records[3].output == "Saturn."


def test_from_deepeval__evaluation_result_objects():
    metric = SimpleNamespace
    result = SimpleNamespace(
        test_results=[
            SimpleNamespace(
                name="a",
                input="x",
                actual_output="y",
                metrics_data=[metric(name="Faithfulness", score=0.8, success=True, reason="ok")],
            ),
            SimpleNamespace(
                name="b",
                input="x2",
                actual_output="y2",
                metrics_data=[
                    metric(
                        name="Faithfulness", score=None, success=False, reason=None, error="timeout"
                    )
                ],
            ),
        ]
    )

    records = from_deepeval(result, "Faithfulness")

    assert records[0] == JudgeRecord(
        id="a", passed=True, score=0.8, reason="ok", input="x", output="y"
    )
    assert records[1].passed is None and records[1].extra == {"error": "timeout"}


def test_from_deepeval__id_field_and_missing_metric():
    records = from_deepeval(DEEPEVAL, "Not There", id_field="input")

    assert records[0].id == "What is the capital of France?"
    assert all(r.passed is None for r in records)


def test_deepeval_metric_names():
    assert deepeval_metric_names(DEEPEVAL) == ["Correctness [GEval]", "Answer Relevancy"]


def test_from_deepeval__not_a_run__error():
    with pytest.raises(ValueError, match="DeepEval"):
        from_deepeval({"nothing": 1}, "x")


# ------------------------------------------------------------------ alignment


def test_align__reports_every_unpaired_item():
    records = [
        JudgeRecord("a", True),
        JudgeRecord("b", False),
        JudgeRecord("c", None),
        JudgeRecord("d", True),
    ]

    pairs = align(records, {"a": "pass", "b": "pass", "c": "fail", "e": "fail"})

    assert pairs.ids == ["a", "b"]
    assert pairs.judge == ["pass", "fail"]
    assert pairs.human == ["pass", "pass"]
    assert pairs.no_verdict == ["c"]
    assert pairs.missing_human == ["d"]
    assert pairs.missing_judge == ["e"]
    assert len(pairs) == 2


def test_align__pairs_and_threshold_labeler():
    records = from_deepeval(DEEPEVAL, "Correctness [GEval]")

    pairs = align(
        records,
        [("q1", "pass"), ("q2", "fail"), ("q3", "fail"), ("q4", "fail")],
        labeler=threshold_labeler(0.6),
    )

    assert pairs.judge == ["pass", "fail", "pass", "fail"]
    result = agreement(pairs.judge, pairs.human)
    assert result.n == 4 and result.percent_agreement == pytest.approx(0.75)


def test_bin_labeler():
    label = bin_labeler([0.4, 0.7], ["bad", "ok", "good"])

    assert [label(JudgeRecord("x", None, s)) for s in (0.1, 0.4, 0.69, 0.7, 1.0)] == [
        "bad",
        "ok",
        "ok",
        "good",
        "good",
    ]
    assert label(JudgeRecord("x", True, None)) is None


@pytest.mark.parametrize("edges, names", [([0.5], ["a"]), ([0.7, 0.4], ["a", "b", "c"])])
def test_bin_labeler__bad_arguments(edges, names):
    with pytest.raises(ValueError):
        bin_labeler(edges, names)


# ------------------------------------------------------------------------ CLI


def test_cli_promptfoo(tmp_path, capsys):
    human = _write_human(tmp_path, ["q1,pass", "q2,fail", "q3,pass", "q4,PASS", "q9,pass"])

    code = main(
        [
            "promptfoo",
            str(PROMPTFOO),
            "--human",
            str(human),
            "--assertion",
            "correct",
            "--id-var",
            "id",
            "--bootstrap",
            "0",
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "Items:             4 (1 not in the judge results)" in out
    assert "Percent agreement: 75.0%" in out


def test_cli_deepeval_threshold_and_min_kappa(tmp_path, capsys):
    human = _write_human(
        tmp_path, ["q1,pass", "q2,fail", "q3,pass", "q4,fail"], header="name,human"
    )
    args = [
        "deepeval",
        str(DEEPEVAL),
        "--metric",
        "Correctness [GEval]",
        "--human",
        str(human),
        "--id-col",
        "name",
        "--label-col",
        "human",
        "--bootstrap",
        "0",
    ]

    assert main(args + ["--threshold", "0.6", "--min-kappa", "0.9"]) == 0
    assert "Percent agreement: 100.0%" in capsys.readouterr().out

    assert main(args + ["--min-kappa", "0.9"]) == 1


def test_cli_deepeval_json_output(tmp_path, capsys):
    human = _write_human(tmp_path, ["q1,pass", "q2,fail"])

    main(
        [
            "deepeval",
            str(DEEPEVAL),
            "--metric",
            "Correctness [GEval]",
            "--human",
            str(human),
            "--bootstrap",
            "0",
            "--format",
            "json",
        ]
    )

    data = json.loads(capsys.readouterr().out)
    assert data["agreement"]["n"] == 2


def test_cli_bad_human_columns(tmp_path):
    human = _write_human(tmp_path, ["q1,pass"], header="item,verdict")

    with pytest.raises(SystemExit, match="Column"):
        main(["promptfoo", str(PROMPTFOO), "--human", str(human)])


def test_cli_missing_results_file(tmp_path):
    human = _write_human(tmp_path, ["q1,pass"])

    with pytest.raises(SystemExit):
        main(["promptfoo", str(tmp_path / "nope.json"), "--human", str(human)])
