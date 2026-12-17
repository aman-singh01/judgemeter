# Where does GPT-4 flip its verdict? A follow-up on MT-Bench

**TL;DR:** The [MT-Bench case study](README.md) found that GPT-4 changes its verdict in 15.8% of comparisons when the two answers are swapped. Those flips are not spread evenly. They concentrate where the two models are close in quality (3 flips in 160 comparisons for GPT-4 vs LLaMA-13B, 55 in 160 for Claude v1 vs GPT-3.5), and where the human experts also found the comparison hard to call.

```bash
pip install numpy scipy
python examples/mt_bench/where_gpt4_flips.py
```

The script reads the same bundled vote file as the case study and runs in about 15 seconds. Its full output is reproduced below.

## What was tested

A flip is a GPT-4 verdict recorded as "tie (inconsistent)": its two answer orders disagreed. The public dataset keeps only that consolidated label, so this analysis cannot say which position GPT-4 favours, only when its verdict depends on position.

Five hypotheses were written down before running the tests (see the top of the script), with a Bonferroni threshold of 0.01 for five tests. One caveat on that: the turn 1 and turn 2 flip rates were already in the earlier write-up, so H4 was not a blind test.

| | Hypothesis | Result |
| --- | --- | --- |
| H1 | The flip rate differs by question category | Suggestive only: p = 0.038 at the question level, above the 0.01 threshold |
| H2 | Flips are more common when the two models are closer in quality | Supported: Spearman rho = -0.87, p = 2.3e-05 over 15 model pairs |
| H3 | Flips are more common where experts found the comparison contested | Supported, and it survives stratifying: odds ratio 1.65 (95% CI 1.18 to 2.21) |
| H4 | The flip rate differs between turn 1 and turn 2 | No difference: 15.7% vs 16.0%, p = 0.87 |
| H5 | Experts call ties more often where GPT-4 flipped | Supported: 38.3% vs 20.3% of votes, a difference of 18.0 points (95% CI 12.6 to 23.3) |

## Results

### Flips follow the quality gap between the two models (H2)

Each model's quality is its overall win rate in the human votes (ties count as half). Ordering the 15 model pairs by the gap in that win rate:

| Model pair | Win-rate gap | Flips |
| --- | ---: | ---: |
| claude-v1 vs gpt-3.5-turbo | 0.002 | 55/160 (34.4%) |
| gpt-3.5-turbo vs gpt-4 | 0.081 | 24/160 (15.0%) |
| claude-v1 vs gpt-4 | 0.083 | 44/160 (27.5%) |
| alpaca-13b vs llama-13b | 0.133 | 25/160 (15.6%) |
| claude-v1 vs vicuna-13b-v1.2 | 0.170 | 41/160 (25.6%) |
| gpt-3.5-turbo vs vicuna-13b-v1.2 | 0.172 | 50/160 (31.2%) |
| alpaca-13b vs vicuna-13b-v1.2 | 0.193 | 27/160 (16.9%) |
| gpt-4 vs vicuna-13b-v1.2 | 0.253 | 17/160 (10.6%) |
| llama-13b vs vicuna-13b-v1.2 | 0.326 | 23/160 (14.4%) |
| alpaca-13b vs claude-v1 | 0.363 | 18/160 (11.2%) |
| alpaca-13b vs gpt-3.5-turbo | 0.365 | 22/160 (13.8%) |
| alpaca-13b vs gpt-4 | 0.446 | 6/160 (3.8%) |
| claude-v1 vs llama-13b | 0.496 | 12/160 (7.5%) |
| gpt-3.5-turbo vs llama-13b | 0.498 | 13/160 (8.1%) |
| gpt-4 vs llama-13b | 0.579 | 3/160 (1.9%) |

Spearman rho is -0.87 (p = 2.3e-05). Leaving out each of the six models in turn keeps rho between -0.92 and -0.79, so no single model drives it. Close calls are exactly what teams run when they pick between similar candidates, so position bias costs the most in the comparisons that matter most.

### Experts also find these comparisons harder (H3, H5)

Of 2,400 comparisons, 1,814 have at least one expert vote. Calling a comparison contested when an expert voted tie or the experts disagreed:

| Experts | Flip rate |
| --- | ---: |
| Contested (682 comparisons) | 24.9% (95% CI 21.8 to 28.3) |
| Unanimous on a winner (1,132 comparisons) | 10.6% (95% CI 8.9 to 12.5) |

The raw odds ratio is 2.80. Part of that comes from category and model pair, so I also computed Mantel-Haenszel odds ratios stratified on them, with intervals from resampling the 80 questions:

| Stratified by | Odds ratio (95% CI) |
| --- | ---: |
| Category | 2.61 (1.90 to 3.66) |
| Model pair | 2.08 (1.48 to 2.85) |
| Category and model pair | 1.65 (1.18 to 2.21) |

The effect shrinks as controls are added but the interval stays above 1. Separately, 38.3% of expert votes (212 of 554) are ties where GPT-4 flipped, against 20.3% (568 of 2,801) where it did not. This supports reading "tie (inconsistent)" as a hard-to-call comparison rather than random noise.

### Categories: suggestive, not established (H1)

| Category | Flip rate |
| --- | ---: |
| reasoning | 22.7% |
| coding | 19.7% |
| math | 19.0% |
| extraction | 15.0% |
| humanities | 14.0% |
| roleplay | 13.7% |
| stem | 13.7% |
| writing | 9.0% |

A chi-square test over the 2,400 comparisons gives p = 0.00011, but that treats them as independent and they are not: each question appears in 30 comparisons. At the level of the 80 questions (10 per category) a Kruskal-Wallis test gives p = 0.038. That is above the 0.01 threshold, so the pattern (more flips on reasoning, coding and math, fewest on writing) is worth checking with more questions, not worth relying on.

### Turn does not matter (H4)

Turn 1: 15.7% (188 of 1,200). Turn 2: 16.0% (192 of 1,200). Odds ratio 0.98, p = 0.87.

## What to take from this

- **Evaluate both orders, and treat a disagreement as a low-confidence call, not as noise.** The flips line up with how hard the comparison is for people too.
- **Expect the most order dependence when the candidates are close.** A judge that looks very consistent on a strong-vs-weak benchmark overstates its consistency for the comparisons you usually care about.
- **Report flips per model pair, not only overall.** The 15.8% overall figure hides a range from 1.9% to 34.4%.

## Limits

- **One judge, one benchmark.** This is GPT-4 as it was in 2023 on 80 MT-Bench questions. It says nothing about other judges or tasks.
- **The direction of the bias is not measurable.** The public file has no per-order verdicts, so these results cannot say whether GPT-4 favours the first or the second answer.
- **The quality gap and the "contested" label come from the same expert votes.** H2, H3 and H5 therefore overlap: a tie vote feeds all three. They are consistent with each other, but they are not three independent confirmations.
- **15 model pairs share six models.** The pairs are not independent. The leave-one-model-out check guards against one model driving H2 but does not make 15 points a large sample.
- **Correlation, not cause.** The data cannot show that closeness causes flips, only that they go together.
- **The question-level intervals** resample the 80 questions. They do not capture variation between judges or between sessions of the same judge.

## Full output

```text
GPT-4 comparisons: 2400; flips: 15.8% (380/2400; 95% CI 14.4 to 17.3)

H1  flip rate by question category
    writing     9.0% (27/300; 95% CI 6.3 to 12.8)
    roleplay    13.7% (41/300; 95% CI 10.2 to 18.0)
    reasoning   22.7% (68/300; 95% CI 18.3 to 27.7)
    math        19.0% (57/300; 95% CI 15.0 to 23.8)
    coding      19.7% (59/300; 95% CI 15.6 to 24.5)
    extraction  15.0% (45/300; 95% CI 11.4 to 19.5)
    stem        13.7% (41/300; 95% CI 10.2 to 18.0)
    humanities  14.0% (42/300; 95% CI 10.5 to 18.4)
    chi-square treating all 2400 comparisons as independent: p = 0.00011
    Kruskal-Wallis over the 80 questions (10 per category): p = 0.038
    The same question recurs in 30 comparisons, so the question-level test is the fair one.

H2  flip rate by model pair, ordered by the human win-rate gap
    claude-v1        vs gpt-3.5-turbo    gap 0.002  flips 55/160 (34.4%)
    gpt-3.5-turbo    vs gpt-4            gap 0.081  flips 24/160 (15.0%)
    claude-v1        vs gpt-4            gap 0.083  flips 44/160 (27.5%)
    alpaca-13b       vs llama-13b        gap 0.133  flips 25/160 (15.6%)
    claude-v1        vs vicuna-13b-v1.2  gap 0.170  flips 41/160 (25.6%)
    gpt-3.5-turbo    vs vicuna-13b-v1.2  gap 0.172  flips 50/160 (31.2%)
    alpaca-13b       vs vicuna-13b-v1.2  gap 0.193  flips 27/160 (16.9%)
    gpt-4            vs vicuna-13b-v1.2  gap 0.253  flips 17/160 (10.6%)
    llama-13b        vs vicuna-13b-v1.2  gap 0.326  flips 23/160 (14.4%)
    alpaca-13b       vs claude-v1        gap 0.363  flips 18/160 (11.2%)
    alpaca-13b       vs gpt-3.5-turbo    gap 0.365  flips 22/160 (13.8%)
    alpaca-13b       vs gpt-4            gap 0.446  flips  6/160 (3.8%)
    claude-v1        vs llama-13b        gap 0.496  flips 12/160 (7.5%)
    gpt-3.5-turbo    vs llama-13b        gap 0.498  flips 13/160 (8.1%)
    gpt-4            vs llama-13b        gap 0.579  flips  3/160 (1.9%)
    Spearman rho = -0.87, p = 2.3e-05 over 15 model pairs
    leaving out each model in turn: rho from -0.92 to -0.79

H3  comparisons with at least one expert vote: 1814
    experts contested (a tie vote, or votes differ): 24.9% (170/682; 95% CI 21.8 to 28.3)
    experts unanimous on a winner:                   10.6% (120/1132; 95% CI 8.9 to 12.5)
    odds ratio 2.80, Fisher p = 2.5e-15
    Mantel-Haenszel odds ratio, stratified, with a 95% interval from resampling questions:
      by category                  2.61 (95% CI 1.90 to 3.66)
      by model pair                2.08 (95% CI 1.48 to 2.85)
      by category and model pair   1.65 (95% CI 1.18 to 2.21)

H4  turn 1: 15.7% (188/1200; 95% CI 13.7 to 17.8)
    turn 2: 16.0% (192/1200; 95% CI 14.0 to 18.2)
    odds ratio 0.98, p = 0.87

H5  expert votes that are ties
    where GPT-4 flipped:    38.3% (212/554; 95% CI 34.3 to 42.4)
    where GPT-4 was stable: 20.3% (568/2801; 95% CI 18.8 to 21.8)
    difference 18.0 points (95% CI 12.6 to 23.3, resampling questions)
    odds ratio 2.44, Fisher p = 2.1e-18

p-values for H1..H5 (H1 question-level): 0.0384, 2.3e-05, 2.5e-15, 0.87, 2.1e-18
Bonferroni threshold for five tests: 0.01
```

Data: [lmsys/mt_bench_human_judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments), CC BY 4.0, Zheng et al. (2023). Question categories come from the MT-Bench question file (ids 81 to 160, ten per category in the order writing, roleplay, reasoning, math, coding, extraction, stem, humanities).
