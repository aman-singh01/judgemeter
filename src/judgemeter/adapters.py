"""Load judge verdicts from other eval tools and line them up with human labels.

Two sources are supported:

* promptfoo: the JSON file written by ``promptfoo eval -o results.json``.
* DeepEval: the ``EvaluationResult`` returned by ``deepeval.evaluate()``, or a
  saved test run (``DEEPEVAL_RESULTS_FOLDER``), which uses camelCase keys.

Each loader returns a list of :class:`JudgeRecord`. :func:`align` then pairs
those records with human labels by id, ready for :func:`judgemeter.agreement`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

PathLike = Union[str, "os.PathLike[str]"]
Labeler = Callable[["JudgeRecord"], Hashable]


@dataclass(frozen=True)
class JudgeRecord:
    """One judge verdict on one item."""

    id: str
    passed: Optional[bool]
    score: Optional[float] = None
    reason: Optional[str] = None
    input: Any = None
    output: Any = None
    extra: Dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def label(self) -> Optional[str]:
        """``"pass"`` or ``"fail"``, or ``None`` when the judge gave no verdict."""
        if self.passed is None:
            return None
        return "pass" if self.passed else "fail"


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first present attribute or key, so objects and dicts both work."""
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj and obj[name] is not None:
                return obj[name]
        else:
            value = getattr(obj, name, None)
            if value is not None:
                return value
    return default


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------- promptfoo


def _promptfoo_rows(data: Any) -> List[Mapping[str, Any]]:
    if isinstance(data, Mapping) and "results" in data:
        inner = data["results"]
        # Current format: {"results": {"version": 3, "results": [...]}}
        if isinstance(inner, Mapping) and isinstance(inner.get("results"), list):
            return inner["results"]
        if isinstance(inner, list):
            return inner
    if isinstance(data, list):
        return data
    raise ValueError(
        "Not a promptfoo results file: expected the JSON written by `promptfoo eval -o`."
    )


def _promptfoo_id(row: Mapping[str, Any], id_var: Optional[str]) -> str:
    test = row.get("testCase") or {}
    if id_var is not None:
        variables = row.get("vars") or test.get("vars") or {}
        if id_var not in variables:
            raise ValueError(f"Variable {id_var!r} not found in a promptfoo test case.")
        return str(variables[id_var])
    description = test.get("description")
    if description:
        return str(description)
    return f"test-{row.get('testIdx', '?')}"


def _matches(component: Mapping[str, Any], assertion: str) -> bool:
    spec = component.get("assertion") or {}
    return assertion in (spec.get("metric"), spec.get("type"))


def load_promptfoo(
    source: Union[PathLike, Mapping[str, Any]],
    *,
    assertion: Optional[str] = None,
    id_var: Optional[str] = None,
    prompt_idx: Optional[int] = None,
    provider: Optional[str] = None,
) -> List[JudgeRecord]:
    """Read verdicts from a promptfoo results file (or its parsed JSON).

    By default each record carries the overall verdict of the test case. Pass
    ``assertion`` (a ``metric`` name or an assertion ``type``) to use one
    assertion instead, typically your ``llm-rubric`` judge. Records are keyed by
    the test ``description``, or by the variable named in ``id_var``.

    When the eval ran several prompts or providers, choose one with
    ``prompt_idx`` or ``provider``; otherwise ids would repeat.
    """
    if isinstance(source, Mapping):
        data = source
    else:
        with open(source, encoding="utf-8-sig") as f:
            data = json.load(f)

    records: List[JudgeRecord] = []
    for row in _promptfoo_rows(data):
        if prompt_idx is not None and row.get("promptIdx") != prompt_idx:
            continue
        if provider is not None:
            info = row.get("provider") or {}
            if provider not in (info.get("id"), info.get("label")):
                continue

        grading = row.get("gradingResult") or {}
        passed: Optional[bool] = grading.get("pass", row.get("success"))
        score = _as_float(grading.get("score", row.get("score")))
        reason = grading.get("reason") or row.get("error")

        if assertion is not None:
            component = next(
                (c for c in grading.get("componentResults") or [] if _matches(c, assertion)),
                None,
            )
            if component is None:
                passed, score, reason = None, None, None
            else:
                passed = component.get("pass")
                score = _as_float(component.get("score"))
                reason = component.get("reason")

        test = row.get("testCase") or {}
        response = row.get("response") or {}
        records.append(
            JudgeRecord(
                id=_promptfoo_id(row, id_var),
                passed=None if passed is None else bool(passed),
                score=score,
                reason=reason,
                input=row.get("vars") or test.get("vars"),
                output=response.get("output"),
                extra={"promptIdx": row.get("promptIdx"), "testIdx": row.get("testIdx")},
            )
        )
    _check_unique(records, "Pass prompt_idx or provider to pick one prompt/provider.")
    return records


# ---------------------------------------------------------------------- DeepEval


def _deepeval_cases(source: Any) -> List[Any]:
    if isinstance(source, (str, os.PathLike)):
        with open(source, encoding="utf-8-sig") as f:
            source = json.load(f)
    cases = _get(source, "test_results", "testCases", "test_cases")
    if cases is None and isinstance(source, list):
        cases = source
    if cases is None:
        raise ValueError("Not a DeepEval result: expected an EvaluationResult or a saved test run.")
    return list(cases)


def from_deepeval(source: Any, metric: str, *, id_field: str = "name") -> List[JudgeRecord]:
    """Read one metric's verdicts from a DeepEval run.

    ``source`` is the ``EvaluationResult`` returned by ``deepeval.evaluate()``,
    its ``test_results`` list, a saved test-run dict, or a path to that JSON.
    ``metric`` is the metric name as DeepEval reports it, e.g. ``"Correctness
    [GEval]"`` or ``"Faithfulness"``. Records are keyed by the test case
    ``name`` unless ``id_field`` names another field (``"input"``, say).
    """
    records: List[JudgeRecord] = []
    for i, case in enumerate(_deepeval_cases(source)):
        if id_field == "name":
            case_id = _get(case, "name", default=f"test_case_{i}")
        else:
            case_id = _get(case, id_field, _camel(id_field))
            if case_id is None:
                raise ValueError(f"Field {id_field!r} missing on a DeepEval test case.")
        metrics = _get(case, "metrics_data", "metricsData", default=[]) or []
        data = next((m for m in metrics if _get(m, "name") == metric), None)
        if data is None:
            passed = score = reason = None
            error = None
        else:
            error = _get(data, "error")
            passed = None if error else _get(data, "success")
            score = None if error else _as_float(_get(data, "score"))
            reason = _get(data, "reason")
        records.append(
            JudgeRecord(
                id=str(case_id),
                passed=None if passed is None else bool(passed),
                score=score,
                reason=reason,
                input=_get(case, "input"),
                output=_get(case, "actual_output", "actualOutput"),
                extra={"error": error} if error else {},
            )
        )
    _check_unique(records, "Pass id_field to key test cases by another field.")
    return records


def deepeval_metric_names(source: Any) -> List[str]:
    """Metric names present in a DeepEval run, to find the right ``metric``."""
    seen: Dict[str, None] = {}
    for case in _deepeval_cases(source):
        for m in _get(case, "metrics_data", "metricsData", default=[]) or []:
            name = _get(m, "name")
            if name:
                seen.setdefault(name, None)
    return list(seen)


def _camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(part.title() for part in rest)


# ------------------------------------------------------------------- alignment


def _check_unique(records: Sequence[JudgeRecord], hint: str) -> None:
    seen = set()
    dupes = []
    for r in records:
        if r.id in seen:
            dupes.append(r.id)
        seen.add(r.id)
    if dupes:
        shown = ", ".join(sorted(set(dupes))[:5])
        raise ValueError(f"Duplicate ids: {shown}. {hint}")


def threshold_labeler(cutoff: float) -> Labeler:
    """Label by score instead of the tool's own pass/fail: ``score >= cutoff``."""

    def label(record: JudgeRecord) -> Optional[str]:
        if record.score is None:
            return None
        return "pass" if record.score >= cutoff else "fail"

    return label


def bin_labeler(edges: Sequence[float], names: Sequence[Hashable]) -> Labeler:
    """Bucket scores into ordinal labels for weighted kappa.

    ``edges`` are the lower bounds of every bucket after the first, so
    ``bin_labeler([0.4, 0.7], ["bad", "ok", "good"])`` maps scores below 0.4 to
    ``"bad"``, 0.4 up to 0.7 to ``"ok"`` and 0.7 and above to ``"good"``.
    """
    if len(names) != len(edges) + 1:
        raise ValueError("Need exactly one more name than edges.")
    if list(edges) != sorted(edges):
        raise ValueError("edges must be in increasing order.")

    def label(record: JudgeRecord) -> Optional[Hashable]:
        if record.score is None:
            return None
        bucket = sum(1 for edge in edges if record.score >= edge)
        return names[bucket]

    return label


@dataclass
class Alignment:
    """Judge and human labels paired by id, plus what could not be paired."""

    ids: List[str]
    judge: List[Hashable]
    human: List[Hashable]
    missing_human: List[str]
    missing_judge: List[str]
    no_verdict: List[str]

    def __len__(self) -> int:
        return len(self.ids)


def align(
    records: Iterable[JudgeRecord],
    human: Union[Mapping[str, Hashable], Iterable[Tuple[str, Hashable]]],
    *,
    labeler: Optional[Labeler] = None,
) -> Alignment:
    """Pair judge records with human labels by id.

    ``human`` maps item id to the human label (a dict, or ``(id, label)``
    pairs). Judge labels come from ``record.label`` (``"pass"``/``"fail"``)
    unless ``labeler`` is given. Items without a judge verdict, or missing on
    either side, are listed in the result rather than silently dropped.
    """
    human_map: Dict[str, Hashable] = {}
    pairs = human.items() if isinstance(human, Mapping) else human
    for key, value in pairs:
        human_map[str(key)] = value

    get_label = labeler or (lambda r: r.label)
    out = Alignment([], [], [], [], [], [])
    judged = set()
    for record in records:
        judged.add(record.id)
        if record.id not in human_map:
            out.missing_human.append(record.id)
            continue
        value = get_label(record)
        if value is None:
            out.no_verdict.append(record.id)
            continue
        out.ids.append(record.id)
        out.judge.append(value)
        out.human.append(human_map[record.id])
    out.missing_judge = [k for k in human_map if k not in judged]
    return out
