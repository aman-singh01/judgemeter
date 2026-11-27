"""How far can GPT-4 be trusted as a judge? A judgemeter case study on MT-Bench.

Data: the MT-Bench human judgments dataset (Zheng et al., 2023, "Judging
LLM-as-a-judge with MT-Bench and Chatbot Arena", CC BY 4.0,
https://huggingface.co/datasets/lmsys/mt_bench_human_judgments). Experts and
GPT-4 compared pairs of answers from six models to 80 multi-turn questions.
``mt_bench_votes.csv.gz`` keeps the vote columns of both splits (no answer
text); ``--from-parquet`` rebuilds the same numbers from the original files.

Run from the repository root:

    python examples/mt_bench/case_study.py
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
from collections import Counter, defaultdict
from pathlib import Path

import judgemeter as jm

HERE = Path(__file__).parent
FIRST, SECOND, TIE = "first", "second", "tie"


def load_votes(path: Path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_parquet(gpt4_path: str, human_path: str):
    import pandas as pd  # only needed for this option

    cols = ["question_id", "model_a", "model_b", "turn", "judge", "winner"]
    frames = [pd.read_parquet(p, columns=cols) for p in (gpt4_path, human_path)]
    return pd.concat(frames).astype(str).to_dict("records")


def canonical(vote):
    """Key the comparison by an ordered model pair and express the verdict
    relative to that order, so votes recorded as (a, b) and (b, a) line up."""
    a, b = vote["model_a"], vote["model_b"]
    winner = vote["winner"]
    swapped = a > b
    pair = (b, a) if swapped else (a, b)
    if winner.startswith("tie"):
        label = TIE
    else:
        won_first = (winner == "model_a") != swapped
        label = FIRST if won_first else SECOND
    key = (int(vote["question_id"]), pair, int(vote["turn"]))
    return key, label


def without_ties(judge, human):
    kept = [(j, h) for j, h in zip(judge, human, strict=True) if TIE not in (j, h)]
    return [j for j, _ in kept], [h for _, h in kept]


def show(title, result):
    lo, hi = result.kappa_ci
    print(
        f"{title:<38} n={result.n:<5} agreement={result.percent_agreement:6.1%}  "
        f"kappa={result.kappa:.3f} [{lo:.3f}, {hi:.3f}]  ({result.interpretation})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--votes", default=HERE / "mt_bench_votes.csv.gz", type=Path)
    parser.add_argument(
        "--from-parquet",
        nargs=2,
        metavar=("GPT4_PAIR", "HUMAN"),
        help="Paths or URLs of the two original parquet files (needs pandas, pyarrow).",
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    votes = load_parquet(*args.from_parquet) if args.from_parquet else load_votes(args.votes)

    gpt4 = {}
    gpt4_raw = Counter()
    humans = defaultdict(list)
    for vote in votes:
        key, label = canonical(vote)
        if vote["judge"] == "gpt4_pair":
            gpt4[key] = label
            gpt4_raw[(int(vote["turn"]), vote["winner"])] += 1
        else:
            humans[key].append((vote["judge"], label))

    n_human = sum(len(v) for v in humans.values())
    print(f"{len(gpt4)} GPT-4 verdicts, {n_human} human votes on {len(humans)} comparisons\n")

    # 1. GPT-4 against each human vote on the same comparison.
    judge, human = [], []
    for key, ratings in humans.items():
        if key in gpt4:
            for _, label in ratings:
                judge.append(gpt4[key])
                human.append(label)
    labels = [FIRST, TIE, SECOND]
    kw = {"labels": labels, "bootstrap": args.bootstrap, "seed": 0}
    print("Agreement with human experts")
    show("GPT-4 vs human", jm.agreement(judge, human, **kw))
    show("GPT-4 vs human, ties excluded", jm.agreement(*without_ties(judge, human), **kw))

    # 2. Humans against each other: every pair of different judges per comparison.
    first, second = [], []
    for ratings in humans.values():
        for (_, x), (_, y) in itertools.combinations(sorted(ratings), 2):
            first.append(x)
            second.append(y)
    show("human vs human", jm.agreement(first, second, **kw))
    show("human vs human, ties excluded", jm.agreement(*without_ties(first, second), **kw))

    # 3. Label use: does the judge over- or under-use ties?
    print("\nHow often each verdict is used")
    for name, values in (("GPT-4", list(gpt4.values())), ("humans", human)):
        dist = jm.label_distribution(values)
        print(f"  {name:<7}" + "  ".join(f"{k}={dist.get(k, 0):.1%}" for k in labels))

    # 4. Position consistency. GPT-4 judged every pair in both orders; when the
    # two verdicts disagreed the dataset records "tie (inconsistent)".
    print("\nPosition consistency (verdict unchanged when the answers are swapped)")
    for turn in (1, 2):
        total = sum(n for (t, _), n in gpt4_raw.items() if t == turn)
        flipped = gpt4_raw[(turn, "tie (inconsistent)")]
        print(f"  turn {turn}: {1 - flipped / total:.1%} consistent ({flipped}/{total} flipped)")
    total = sum(gpt4_raw.values())
    flipped = sum(n for (_, w), n in gpt4_raw.items() if w == "tie (inconsistent)")
    print(f"  overall: {1 - flipped / total:.1%} consistent ({flipped}/{total} flipped)")


if __name__ == "__main__":
    main()
