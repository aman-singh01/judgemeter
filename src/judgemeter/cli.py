"""Command line.

``judgemeter agreement labels.csv --judge judge --human human``
``judgemeter promptfoo results.json --human labels.csv``
``judgemeter deepeval test_run.json --metric Faithfulness --human labels.csv``
"""

from __future__ import annotations

import argparse
import csv
import sys
from typing import List, Optional, Sequence

from judgemeter import __version__
from judgemeter.adapters import align, from_deepeval, load_promptfoo, threshold_labeler
from judgemeter.agreement import agreement
from judgemeter.report import ReliabilityReport


def _read_columns(path: str, judge_col: str, human_col: str):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        missing = [c for c in (judge_col, human_col) if c not in fields]
        if missing:
            raise SystemExit(
                f"Column(s) not found in {path}: {', '.join(missing)}. "
                f"Available: {', '.join(fields)}"
            )
        judge: List[str] = []
        human: List[str] = []
        skipped = 0
        for row in reader:
            j, h = (row.get(judge_col) or "").strip(), (row.get(human_col) or "").strip()
            if not j or not h:
                skipped += 1
                continue
            judge.append(j)
            human.append(h)
    return judge, human, skipped


def _read_human(path: str, id_col: str, label_col: str):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        missing = [c for c in (id_col, label_col) if c not in fields]
        if missing:
            raise SystemExit(
                f"Column(s) not found in {path}: {', '.join(missing)}. "
                f"Available: {', '.join(fields)}"
            )
        labels = {}
        for row in reader:
            key = (row.get(id_col) or "").strip()
            value = (row.get(label_col) or "").strip().lower()
            if key and value:
                labels[key] = value
    return labels


def _add_output_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--labels",
        help="Comma-separated label order, e.g. 'bad,ok,good'. Needed for weighted kappa "
        "when labels don't sort naturally.",
    )
    parser.add_argument(
        "--weights", choices=["linear", "quadratic"], help="Weighted kappa for ordinal labels."
    )
    parser.add_argument(
        "--bootstrap", type=int, default=1000, help="Resamples for the kappa CI (0 to skip)."
    )
    parser.add_argument(
        "--format", choices=["text", "markdown", "json"], default="text", help="Output format."
    )
    parser.add_argument("--name", default="judge", help="Judge name shown in the report.")
    parser.add_argument(
        "--min-kappa",
        type=float,
        help="Exit with status 1 if kappa is below this value (useful in CI).",
    )


def _add_human_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--human", required=True, help="CSV of human labels, one row per item.")
    parser.add_argument("--id-col", default="id", help="Item id column in the human CSV.")
    parser.add_argument(
        "--label-col",
        default="label",
        help="Human label column: pass/fail, unless --threshold or --labels say otherwise.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Label the judge by score >= threshold instead of its own pass/fail.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="judgemeter", description="Measure how far an LLM judge can be trusted."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    agree = sub.add_parser(
        "agreement", help="Agreement between judge labels and human labels in a CSV."
    )
    agree.add_argument("csv", help="CSV file with one row per item.")
    agree.add_argument("--judge", required=True, help="Column with the judge's labels.")
    agree.add_argument("--human", required=True, help="Column with the human labels.")
    _add_output_options(agree)

    pf = sub.add_parser(
        "promptfoo", help="Agreement between a promptfoo results file and human labels."
    )
    pf.add_argument("results", help="JSON written by `promptfoo eval -o results.json`.")
    pf.add_argument(
        "--assertion",
        help="Use one assertion (its metric name or type, e.g. llm-rubric) instead of "
        "the overall test result.",
    )
    pf.add_argument(
        "--id-var", help="Test variable holding the item id (default: test description)."
    )
    pf.add_argument("--prompt-idx", type=int, help="Prompt index, if the eval had several.")
    pf.add_argument("--provider", help="Provider id or label, if the eval had several.")
    _add_human_options(pf)
    _add_output_options(pf)

    de = sub.add_parser(
        "deepeval", help="Agreement between a saved DeepEval test run and human labels."
    )
    de.add_argument("run", help="Saved DeepEval test run JSON (DEEPEVAL_RESULTS_FOLDER).")
    de.add_argument("--metric", required=True, help="Metric name, e.g. 'Faithfulness'.")
    de.add_argument("--id-field", default="name", help="Test case field used as the item id.")
    _add_human_options(de)
    _add_output_options(de)
    return parser


def _report(args, judge, human, note: str) -> int:
    if not judge:
        raise SystemExit("No items with both a judge label and a human label.")
    labels = [x.strip() for x in args.labels.split(",")] if args.labels else None
    try:
        result = agreement(
            judge,
            human,
            labels=labels,
            weights=args.weights,
            bootstrap=args.bootstrap,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    report = ReliabilityReport(judge_name=args.name, agreement=result)

    if args.format == "json":
        print(report.to_json())
    elif args.format == "markdown":
        print(report.to_markdown(), end="")
    else:
        kappa = "n/a" if result.kappa != result.kappa else f"{result.kappa:.3f}"
        print(f"Items:             {result.n}" + (f" ({note})" if note else ""))
        print(f"Percent agreement: {result.percent_agreement:.1%}")
        line = f"Cohen's kappa:     {kappa} ({result.interpretation})"
        if result.kappa_ci:
            lo, hi = result.kappa_ci
            line += f", {result.confidence:.0%} CI {lo:.3f} to {hi:.3f}"
        print(line)

    if args.min_kappa is not None and not result.kappa >= args.min_kappa:
        print(f"Kappa is below the required {args.min_kappa}.", file=sys.stderr)
        return 1
    return 0


def _aligned(records, args) -> int:
    human = _read_human(args.human, args.id_col, args.label_col)
    labeler = threshold_labeler(args.threshold) if args.threshold is not None else None
    pairs = align(records, human, labeler=labeler)
    skipped = []
    if pairs.missing_human:
        skipped.append(f"{len(pairs.missing_human)} without a human label")
    if pairs.missing_judge:
        skipped.append(f"{len(pairs.missing_judge)} not in the judge results")
    if pairs.no_verdict:
        skipped.append(f"{len(pairs.no_verdict)} without a judge verdict")
    judge = [str(x).lower() for x in pairs.judge]
    return _report(args, judge, pairs.human, ", ".join(skipped))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        if args.command == "agreement":
            judge, human, skipped = _read_columns(args.csv, args.judge, args.human)
            return _report(args, judge, human, f"{skipped} skipped" if skipped else "")
        if args.command == "promptfoo":
            records = load_promptfoo(
                args.results,
                assertion=args.assertion,
                id_var=args.id_var,
                prompt_idx=args.prompt_idx,
                provider=args.provider,
            )
            return _aligned(records, args)
        if args.command == "deepeval":
            return _aligned(from_deepeval(args.run, args.metric, id_field=args.id_field), args)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    return 0  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
