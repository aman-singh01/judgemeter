# Changelog

## Unreleased

- The browser app now shows the same single-class kappa note as the command line and the Markdown report, and its copied report includes it. The note is checked against the Python library in the browser-parity tests.

## 0.3.1

- `agreement()` now returns `warnings`: when every human label (or every judge label) is the same class, kappa is 0 by construction, and the result, the command-line text and the Markdown report say so and point to percent agreement. The browser app does not show this note yet
- Example: a second case study on LLMBar (GPT-4 and PaLM 2, 15 prompting setups): order flips, accuracy among consistent verdicts, and paired bootstrap differences between setups. Notes that kappa is 0 when every gold label is the same

## 0.3.0

- GitHub Action (`aman-singh01/judgemeter`): runs the agreement check on a CSV, writes the report to the job summary and fails below `min-kappa`
- CLI: `judgemeter position` (CSV with item, first, winner) and `judgemeter consistency` (CSV with item, answer); pass the other file with `--consistency` / `--position` to add the stability-versus-bias check. Rows with an empty cell are reported by row number
- Web app: download the report as Markdown, download an example CSV for each check, and row-specific error messages
- CI now runs the browser app's maths and the Python library on the same data and fails on any difference
- `stability_bias_check()`: flags a judge that repeats itself across runs (above 95%) but is biased by answer order (more than 10 points from chance); included in `ReliabilityReport` when position bias and self-consistency are both measured

## 0.2.0

- `load_promptfoo()`: read judge verdicts from a promptfoo results file, overall or for one assertion (by metric name or type), keyed by test description or a test variable
- `from_deepeval()`: read one metric's verdicts from a DeepEval `EvaluationResult` or a saved test run; `deepeval_metric_names()` lists what is available
- `align()`: pair judge verdicts with human labels by id, reporting items missing on either side or without a verdict
- `threshold_labeler()` and `bin_labeler()`: label by score instead of pass/fail, including ordinal buckets for weighted kappa
- `judgemeter promptfoo` and `judgemeter deepeval` commands

## 0.1.0

First release.

- `agreement()` and `cohen_kappa()`: judge vs human agreement with unweighted, linear and quadratic kappa, bootstrap confidence intervals and Landis & Koch interpretation
- `position_consistency()` and `position_bias()`: winner stability across cyclic orderings, first-position win rate and an exact binomial test
- `self_consistency()` and `self_consistency_many()`: answer stability across repeated runs
- `ReliabilityReport`: Markdown and JSON summary of any of the checks
- `judgemeter agreement` command for labelled CSV files, with `--min-kappa` for CI
