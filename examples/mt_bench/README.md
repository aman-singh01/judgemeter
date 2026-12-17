# Case study: GPT-4 as a judge on MT-Bench

**TL;DR:** GPT-4 agrees with experts about as well as experts agree with each other (kappa 0.48 vs 0.47), but in 15.8% of comparisons (380 of 2,400) it picks a different winner when the two answers are swapped.

Follow-up: [where those flips happen](where_gpt4_flips.md) (by model pair, question category and expert disagreement).

![GPT-4 vs expert agreement and order-flip rate on MT-Bench](mtbench_chart.png)

Is GPT-4 a trustworthy judge of chatbot answers? This example checks it with judgemeter against 3,355 expert votes from the MT-Bench human judgments dataset ([Zheng et al., 2023](https://arxiv.org/abs/2306.05685)). The dataset pairs those expert votes with 2,400 GPT-4 verdicts on the same comparisons: answers from six models (GPT-4, GPT-3.5, Claude v1, Vicuna-13B, Alpaca-13B, LLaMA-13B) to 80 two-turn questions.

```bash
python examples/mt_bench/case_study.py
```

The script uses only the standard library and judgemeter, and reads the vote columns bundled in `mt_bench_votes.csv.gz`. To start from the original files instead, pass `--from-parquet GPT4_PAIR HUMAN` with the two parquet files from the dataset (needs `pandas` and `pyarrow`). Both give the same numbers.

## Results

Each vote is one of three verdicts: the first answer is better, the second is better, or a tie. Confidence intervals are 95% bootstrap intervals over comparisons (2,000 resamples).

| Comparison | Items | Agreement | Cohen's kappa (95% CI) |
| --- | ---: | ---: | --- |
| GPT-4 vs human | 3,355 | 66.2% | 0.483 (0.458 to 0.507), moderate |
| Human vs human | 2,368 | 65.5% | 0.471 (0.442 to 0.499), moderate |
| GPT-4 vs human, ties excluded | 2,129 | 85.6% | 0.712 (0.682 to 0.742), substantial |
| Human vs human, ties excluded | 1,550 | 82.7% | 0.653 (0.615 to 0.690), substantial |

| Verdict share | First better | Tie | Second better |
| --- | ---: | ---: | ---: |
| GPT-4 | 38.7% | 25.0% | 36.3% |
| Humans | 40.0% | 23.2% | 36.8% |

| Position consistency (same verdict when the two answers are swapped) | |
| --- | ---: |
| Turn 1 | 84.3% (188 of 1,200 flipped) |
| Turn 2 | 84.0% (192 of 1,200 flipped) |
| Overall | 84.2% (380 of 2,400 flipped) |

## What this shows

- **GPT-4 agrees with experts about as well as experts agree with each other.** The percentages reproduce the paper's headline (66% with ties, 85% without). Kappa adds the check the raw percentage cannot: after correcting for chance, GPT-4's agreement with humans (0.48) and humans' agreement with each other (0.47) have overlapping confidence intervals, so the difference is not distinguishable from noise.
- **66% is not as weak as it sounds.** Two experts looking at the same pair agree only 65.5% of the time, so the ceiling is set by how subjective the task is, not by the judge. Reporting a judge's agreement without that human baseline makes it look worse than it is.
- **Ties are where judges disagree.** Dropping ties raises kappa from moderate to substantial for both GPT-4 and humans. If your eval reports a single win rate, the tie policy will move it more than the choice of judge.
- **GPT-4 does not overuse ties.** Its label distribution is within two points of the experts' on every verdict, so agreement is not inflated by a judge hedging on hard cases.
- **About one verdict in six depends on answer order.** In 15.8% of comparisons GPT-4 picked differently once the answers were swapped. The dataset turns those into ties, which is why evaluating both orders matters. `judgemeter.position_consistency()` and `position_bias()` run the same check on your own judge.

## How the comparison is built

- Votes are keyed by question, model pair and turn. Pairs recorded in either order are aligned, and every verdict is expressed relative to the same order.
- GPT-4 vs human pairs each human vote with GPT-4's verdict on the same comparison, so comparisons with several expert votes count once per vote.
- Human vs human uses every pair of different experts who rated the same comparison.
- GPT-4's "tie (inconsistent)" verdicts, where its two orderings disagreed, count as ties for agreement, following the paper.

Data: [lmsys/mt_bench_human_judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments), CC BY 4.0. The bundled file keeps only the `question_id`, `model_a`, `model_b`, `turn`, `judge` and `winner` columns.
