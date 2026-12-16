"""Do the MT-Bench findings about LLM judges hold on a second dataset? LLMBar.

Data: LLMBar (Zeng et al., 2023, "Evaluating Large Language Models at Evaluating
Instruction Following", https://arxiv.org/abs/2310.07641) as packaged for
Gao et al. (2024), "Bayesian Calibration of Win Rate Estimation with LLM
Evaluators": 419 instruction/answer pairs, each with one objectively correct
answer, judged by GPT-4 and PaLM 2 under 15 prompting setups (6,285 rows).
https://huggingface.co/datasets/llm-aes/LLMBar_GPT4_PaLM2

The data is not bundled with judgemeter. Download the parquet file, then run
from the repository root (needs pandas and pyarrow):

    python examples/llmbar/case_study.py path/to/train-00000-of-00001.parquet
"""

from __future__ import annotations

import argparse
import math

import judgemeter as jm


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (centre - half, centre + half)


def pct(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k / n:6.1%} [{lo:5.1%}, {hi:5.1%}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parquet", help="Path to the LLMBar GPT-4/PaLM2 parquet file.")
    args = parser.parse_args()

    import pandas as pd  # only needed for this example

    df = pd.read_parquet(args.parquet)
    expected = {"worker_id", "human_label", "llm_label", "swap_equal", "sub_dataset", "task_id"}
    missing = expected - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")
    if set(df.human_label.unique()) != {0}:
        raise SystemExit("Expected the gold label to be 0 (the first answer) on every row.")

    print(
        f"{len(df)} rows, {df.worker_id.nunique()} judge setups, "
        f"{len(df) // df.worker_id.nunique()} comparisons each\n"
    )

    # The gold answer is always the first one. A verdict only counts as a
    # judgement if the judge gave the same answer when the order was swapped;
    # otherwise the dataset stores a random label (swap_equal is False).
    df = df.assign(
        consistent=df.swap_equal.astype(bool),
        right=(df.llm_label == df.human_label) & df.swap_equal.astype(bool),
        wrong=(df.llm_label != df.human_label) & df.swap_equal.astype(bool),
    )

    print("Per judge setup, 419 comparisons each (95% Wilson intervals)")
    head = ("setup", "same verdict when swapped", "right | consistent", "right, all")
    print("".join(f"{h:<28}" for h in head))
    rows = []
    for worker, g in df.groupby("worker_id"):
        n = len(g)
        c, r = int(g.consistent.sum()), int(g.right.sum())
        rows.append((worker, n, c, r))
    for worker, n, c, r in sorted(rows, key=lambda x: -x[3]):
        print(f"{worker[2:]:<28}{pct(c, n):<28}{pct(r, c):<28}{pct(r, n):<28}")

    print("\nBy subset, GPT-4@Vanilla and PaLM2@Vanilla")
    for worker in ("w_GPT-4@Vanilla", "w_PaLM2@Vanilla"):
        g = df[df.worker_id == worker]
        print(f"  {worker[2:]}")
        for sub, s in g.groupby("sub_dataset"):
            n, c, r = len(s), int(s.consistent.sum()), int(s.right.sum())
            held = r / c if c else float("nan")
            print(f"    {sub:<24} n={n:<4} flipped {1 - c / n:5.1%}  right|consistent {held:5.1%}")

    # Is one setup really better than another? The same 419 comparisons were
    # judged by every setup, so compare them pairwise: resample comparisons and
    # look at the difference in "right and consistent".
    import random

    def paired_difference(a: str, b: str, resamples: int = 2000, seed: int = 0):
        key = ["instruction", "output_1", "output_2"]
        x = df[df.worker_id == a].set_index(key).right.astype(int)
        y = df[df.worker_id == b].set_index(key).right.astype(int)
        if x.index.has_duplicates or y.index.has_duplicates or set(x.index) != set(y.index):
            raise SystemExit("Setups do not cover the same comparisons.")
        d = (x - y.reindex(x.index)).tolist()
        rng = random.Random(seed)
        n = len(d)
        means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
        return sum(d) / n, means[int(0.025 * (resamples - 1))], means[int(0.975 * (resamples - 1))]

    print("\nPaired difference in 'right and consistent' (95% bootstrap interval, 2,000 resamples)")
    for a, b in (
        ("w_GPT-4@Metrics_Reference", "w_GPT-4@Vanilla"),
        ("w_GPT-4@Swap_CoT", "w_GPT-4@Vanilla"),
        ("w_GPT-4@Vanilla", "w_GPT-4@Vanilla_NoRules"),
        ("w_GPT-4@Vanilla", "w_PaLM2@Vanilla"),
    ):
        d, lo, hi = paired_difference(a, b)
        print(f"  {a[2:]} minus {b[2:]}: {d:+6.1%} [{lo:+6.1%}, {hi:+6.1%}]")

    # judgemeter's agreement() on the order-consistent verdicts. Every gold
    # label is the same class, so kappa is 0 by construction however accurate
    # the judge is.
    g = df[(df.worker_id == "w_GPT-4@Vanilla") & df.consistent]
    res = jm.agreement(
        ["first" if x == 0 else "second" for x in g.llm_label],
        ["first"] * len(g),
        labels=["first", "second"],
    )
    print("\njudgemeter.agreement on GPT-4@Vanilla's order-consistent verdicts vs the gold answer:")
    print(f"  agreement {res.percent_agreement:.1%}, kappa {res.kappa:.3f}")
    print("Kappa is 0 here because the gold label never varies; read the agreement, not the kappa.")


if __name__ == "__main__":
    main()
