"""Runs all three checks on a simulated judge, no API key needed.

The simulated judge agrees with the human label most of the time, prefers the
first answer it is shown when two answers are close, and is a little noisy on
repeated runs. Swap `simulated_*` for calls to your own model.

    python examples/demo.py
"""

import random

from judgemeter import (
    ReliabilityReport,
    agreement,
    position_bias,
    self_consistency_many,
)

rng = random.Random(42)

# 1. Agreement: 200 items with a human pass/fail label.
human = [rng.choice(["pass", "fail"]) for _ in range(200)]
judge = [h if rng.random() < 0.85 else rng.choice(["pass", "fail"]) for h in human]

# 2. Position bias: pairs of answers with a hidden quality score.
pairs = [[rng.random(), rng.random()] for _ in range(100)]


def simulated_pairwise_judge(candidates):
    first, second = candidates
    if abs(first - second) < 0.2:
        return 0  # close call: picks whatever it saw first
    return 0 if first > second else 1


# 3. Self-consistency: grading the same 50 items five times each.
borderline = {i: rng.random() < 0.2 for i in range(50)}


def simulated_grader(item):
    if borderline[item]:
        return rng.choice(["pass", "fail"])
    return "pass"


report = ReliabilityReport(
    judge_name="simulated judge",
    agreement=agreement(judge, human, bootstrap=1000),
    position=position_bias(simulated_pairwise_judge, pairs),
    consistency=self_consistency_many(simulated_grader, list(borderline), runs=5),
)
print(report.to_markdown())
