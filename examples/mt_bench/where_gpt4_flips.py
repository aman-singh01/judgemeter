"""Where does GPT-4 change its verdict when the two answers are swapped? (MT-Bench)

The MT-Bench case study reports that GPT-4 flips in 380 of 2,400 comparisons. This
script asks where those flips happen, using the same bundled vote file. A flip is a
GPT-4 verdict recorded as "tie (inconsistent)": its two answer orders disagreed.
The public data does not keep the verdict for each order, so which position GPT-4
favours is not measurable here.

Hypotheses, fixed before looking at the data (alpha 0.05; Bonferroni 0.01 for five):
  H1  the flip rate differs by question category
  H2  the flip rate is higher when the two models are closer in quality
  H3  the flip rate is higher on comparisons the human experts found contested
  H4  the flip rate differs between turn 1 and turn 2
  H5  experts call a tie more often on comparisons where GPT-4 flipped

Needs numpy and scipy (``pip install numpy scipy``). Run from the repository root:

    python examples/mt_bench/where_gpt4_flips.py
"""

from __future__ import annotations

import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

DATA = Path(__file__).with_name("mt_bench_votes.csv.gz")
# MT-Bench question ids 81-160 are 8 categories of 10 questions, in this order.
CATEGORIES = [
    "writing",
    "roleplay",
    "reasoning",
    "math",
    "coding",
    "extraction",
    "stem",
    "humanities",
]
SEED = 20261217
BOOTSTRAPS = 2000


def category(question_id: int) -> str:
    return CATEGORIES[(question_id - 81) // 10]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / d, (centre + half) / d


def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}% ({k}/{n}; 95% CI {100 * lo:.1f} to {100 * hi:.1f})"


def load():
    """GPT-4 comparisons (one per key) and human votes, keyed by (question, turn, model pair)."""
    gpt4, human = {}, defaultdict(list)
    with gzip.open(DATA, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = (int(r["question_id"]), int(r["turn"]), frozenset((r["model_a"], r["model_b"])))
            if r["judge"] == "gpt4_pair":
                gpt4[key] = r["winner"] == "tie (inconsistent)"
            else:
                winner = {"model_a": r["model_a"], "model_b": r["model_b"]}.get(r["winner"], "tie")
                human[key].append((winner, r["model_a"], r["model_b"], r["winner"]))
    return gpt4, human


def main() -> None:
    gpt4, human = load()
    keys = sorted(gpt4, key=lambda k: (k[0], k[1], sorted(k[2])))
    flip = np.array([gpt4[k] for k in keys])
    qid = np.array([k[0] for k in keys])
    cat = np.array([category(q) for q in qid])
    print(f"GPT-4 comparisons: {len(keys)}; flips: {rate(int(flip.sum()), len(keys))}\n")

    # H1 ------------------------------------------------------------------------------
    print("H1  flip rate by question category")
    table = []
    for c in CATEGORIES:
        k, n = int(flip[cat == c].sum()), int((cat == c).sum())
        table.append([k, n - k])
        print(f"    {c:<11} {rate(k, n)}")
    chi2, p_naive, dof, _ = stats.chi2_contingency(np.array(table))
    per_q = np.array([flip[qid == q].mean() for q in sorted(set(qid))])
    per_q_cat = np.array([category(q) for q in sorted(set(qid))])
    groups = [per_q[per_q_cat == c] for c in CATEGORIES]
    kw, p_kw = stats.kruskal(*groups)
    print(f"    chi-square treating all {len(keys)} comparisons as independent: p = {p_naive:.2g}")
    print(f"    Kruskal-Wallis over the 80 questions (10 per category): p = {p_kw:.3f}")
    print(
        "    The same question recurs in 30 comparisons, "
        "so the question-level test is the fair one.\n"
    )

    # human win rate per model, ties = 0.5 ---------------------------------------------
    score = defaultdict(list)
    for votes in human.values():
        for _, a, b, w in votes:
            score[a].append(1.0 if w == "model_a" else 0.5 if w == "tie" else 0.0)
            score[b].append(1.0 if w == "model_b" else 0.5 if w == "tie" else 0.0)
    win = {m: float(np.mean(v)) for m, v in score.items()}

    # H2 ------------------------------------------------------------------------------
    print("H2  flip rate by model pair, ordered by the human win-rate gap")
    pairs = defaultdict(list)
    for k, f in zip(keys, flip, strict=True):
        pairs[k[2]].append(f)
    rows = []
    for pair, flips in pairs.items():
        a, b = sorted(pair)
        rows.append((abs(win[a] - win[b]), a, b, int(sum(flips)), len(flips)))
    rows.sort()
    for gap, a, b, k, n in rows:
        print(f"    {a:<16} vs {b:<16} gap {gap:.3f}  flips {k:>2}/{n} ({100 * k / n:.1f}%)")
    rho, p_rho = stats.spearmanr([r[0] for r in rows], [r[3] / r[4] for r in rows])
    print(f"    Spearman rho = {rho:.2f}, p = {p_rho:.2g} over {len(rows)} model pairs")
    loo = []
    for m in sorted(win):
        sub = [r for r in rows if m not in (r[1], r[2])]
        loo.append(stats.spearmanr([r[0] for r in sub], [r[3] / r[4] for r in sub])[0])
    print(f"    leaving out each model in turn: rho from {min(loo):.2f} to {max(loo):.2f}\n")

    # H3 ------------------------------------------------------------------------------
    has_votes = np.array([k in human for k in keys])
    contested = np.array(
        [
            k in human and ("tie" in {v[0] for v in human[k]} or len({v[0] for v in human[k]}) > 1)
            for k in keys
        ]
    )
    a_k, a_n = int(flip[has_votes & contested].sum()), int((has_votes & contested).sum())
    b_k, b_n = int(flip[has_votes & ~contested].sum()), int((has_votes & ~contested).sum())
    print(f"H3  comparisons with at least one expert vote: {int(has_votes.sum())}")
    print(f"    experts contested (a tie vote, or votes differ): {rate(a_k, a_n)}")
    print(f"    experts unanimous on a winner:                   {rate(b_k, b_n)}")
    odds, p3 = stats.fisher_exact([[a_k, a_n - a_k], [b_k, b_n - b_k]])
    print(f"    odds ratio {odds:.2f}, Fisher p = {p3:.2g}")

    pair_id = np.array([sorted(k[2])[0] + "|" + sorted(k[2])[1] for k in keys])
    uq = sorted(set(qid))
    index_of = {q: i for i, q in enumerate(uq)}
    q_idx = np.array([index_of[q] for q in qid])
    rng = np.random.default_rng(SEED)

    def mantel_haenszel(strata: np.ndarray, weight: np.ndarray) -> float:
        _, sid = np.unique(strata[has_votes], return_inverse=True)
        con, f, w = contested[has_votes], flip[has_votes], weight[has_votes]
        cell = lambda m: np.bincount(sid, weights=w * m)  # noqa: E731
        a, b = cell(con & f), cell(con & ~f)
        c, d = cell(~con & f), cell(~con & ~f)
        n = a + b + c + d
        keep = n > 0
        return float((a[keep] * d[keep] / n[keep]).sum() / (b[keep] * c[keep] / n[keep]).sum())

    print(
        "    Mantel-Haenszel odds ratio, stratified, with a 95% interval from resampling questions:"
    )
    for label, strata in (
        ("by category", cat),
        ("by model pair", pair_id),
        (
            "by category and model pair",
            np.array([c + "/" + p for c, p in zip(cat, pair_id, strict=True)]),
        ),
    ):
        point = mantel_haenszel(strata, np.ones(len(keys)))
        boots = []
        for _ in range(BOOTSTRAPS):
            w = rng.multinomial(len(uq), np.full(len(uq), 1 / len(uq)))[q_idx].astype(float)
            boots.append(mantel_haenszel(strata, w))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"      {label:<28} {point:.2f} (95% CI {lo:.2f} to {hi:.2f})")
    print()

    # H4 ------------------------------------------------------------------------------
    turn = np.array([k[1] for k in keys])
    t1, t2 = (int(flip[turn == t].sum()) for t in (1, 2))
    n1, n2 = (int((turn == t).sum()) for t in (1, 2))
    odds4, p4 = stats.fisher_exact([[t1, n1 - t1], [t2, n2 - t2]])
    print(
        f"H4  turn 1: {rate(t1, n1)}\n    turn 2: {rate(t2, n2)}\n"
        f"    odds ratio {odds4:.2f}, p = {p4:.2g}\n"
    )

    # H5 ------------------------------------------------------------------------------
    tie = {True: [0, 0], False: [0, 0]}
    votes_q: list[tuple[int, bool, bool]] = []
    for k, votes in human.items():
        for v in votes:
            tie[gpt4[k]][0] += v[0] == "tie"
            tie[gpt4[k]][1] += 1
            votes_q.append((k[0], gpt4[k], v[0] == "tie"))
    print("H5  expert votes that are ties")
    print(f"    where GPT-4 flipped:    {rate(*tie[True])}")
    print(f"    where GPT-4 was stable: {rate(*tie[False])}")
    odds5, p5 = stats.fisher_exact(
        [
            [tie[True][0], tie[True][1] - tie[True][0]],
            [tie[False][0], tie[False][1] - tie[False][0]],
        ]
    )
    vq = np.array([(q, f, t) for q, f, t in votes_q], dtype=int)
    diffs = []
    for _ in range(BOOTSTRAPS):
        w = rng.multinomial(len(uq), np.full(len(uq), 1 / len(uq)))
        wv = w[np.array([index_of[q] for q in vq[:, 0]])].astype(float)
        fl, tt = vq[:, 1] == 1, vq[:, 2] == 1
        diffs.append(
            (wv * (fl & tt)).sum() / (wv * fl).sum() - (wv * (~fl & tt)).sum() / (wv * ~fl).sum()
        )
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    gap = 100 * (tie[True][0] / tie[True][1] - tie[False][0] / tie[False][1])
    print(
        f"    difference {gap:.1f} points "
        f"(95% CI {100 * lo:.1f} to {100 * hi:.1f}, resampling questions)"
    )
    print(f"    odds ratio {odds5:.2f}, Fisher p = {p5:.2g}\n")

    print(
        "p-values for H1..H5 (H1 question-level): "
        f"{p_kw:.3g}, {p_rho:.2g}, {p3:.2g}, {p4:.2g}, {p5:.2g}"
    )
    print("Bonferroni threshold for five tests: 0.01")


if __name__ == "__main__":
    main()
