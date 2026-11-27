# Changelog

## 0.1.0

First release.

- `agreement()` and `cohen_kappa()`: judge vs human agreement with unweighted, linear and quadratic kappa, bootstrap confidence intervals and Landis & Koch interpretation
- `position_consistency()` and `position_bias()`: winner stability across cyclic orderings, first-position win rate and an exact binomial test
- `self_consistency()` and `self_consistency_many()`: answer stability across repeated runs
- `ReliabilityReport`: Markdown and JSON summary of any of the checks
- `judgemeter agreement` command for labelled CSV files, with `--min-kappa` for CI
