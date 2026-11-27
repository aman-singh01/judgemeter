"""Command line: ``judgemeter agreement labels.csv --judge judge --human human``."""

from __future__ import annotations

import argparse
import csv
import sys
from typing import List, Optional, Sequence

from judgemeter import __version__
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
    agree.add_argument(
        "--labels",
        help="Comma-separated label order, e.g. 'bad,ok,good'. Needed for weighted kappa "
        "when labels don't sort naturally.",
    )
    agree.add_argument(
        "--weights", choices=["linear", "quadratic"], help="Weighted kappa for ordinal labels."
    )
    agree.add_argument(
        "--bootstrap", type=int, default=1000, help="Resamples for the kappa CI (0 to skip)."
    )
    agree.add_argument(
        "--format", choices=["text", "markdown", "json"], default="text", help="Output format."
    )
    agree.add_argument("--name", default="judge", help="Judge name shown in the report.")
    agree.add_argument(
        "--min-kappa",
        type=float,
        help="Exit with status 1 if kappa is below this value (useful in CI).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "agreement":
        judge, human, skipped = _read_columns(args.csv, args.judge, args.human)
        if not judge:
            raise SystemExit("No rows with both a judge label and a human label.")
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
            print(f"Items:             {result.n}" + (f" ({skipped} skipped)" if skipped else ""))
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


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
