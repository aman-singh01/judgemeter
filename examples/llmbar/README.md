# Case study: do the MT-Bench findings hold on a second dataset?

**TL;DR:** They do not carry over as fixed numbers. On LLMBar, GPT-4 gave a different verdict when the two answers were swapped in 7.2% of comparisons (30 of 419), against 15.8% on MT-Bench, and PaLM 2 with the same prompt did so in 28.4%. How often a judge is moved by answer order depends on the judge, the prompt and the data, so measure it for your own setup.

[LLMBar](https://github.com/princeton-nlp/LLMBar) ([Zeng et al., 2023](https://arxiv.org/abs/2310.07641)) has 419 comparisons, each with one answer that follows the instruction and one that does not. The gold answer is objective by design, which makes it a different test from MT-Bench, where experts disagree with each other. This example uses the packaging by [Gao et al. (2024)](https://arxiv.org/abs/2411.04424): GPT-4 and PaLM 2 under 15 prompting setups, 6,285 rows in all, on [Hugging Face](https://huggingface.co/datasets/llm-aes/LLMBar_GPT4_PaLM2). It is not bundled here, so download the parquet file and run:

```bash
pip install pandas pyarrow
python examples/llmbar/case_study.py path/to/train-00000-of-00001.parquet
```

## How the data is read

- The gold answer is always the first one. A judge counts as having given a verdict only if it gave the same answer with the order swapped (`swap_equal`). Per the dataset card, when the order flips the stored label is assigned at random, so those rows are treated as "flipped", not as right or wrong.
- **Right, all** = right and consistent, as a share of all 419. **Right | consistent** = right, as a share of the verdicts that held when swapped.
- Intervals are 95% Wilson intervals. Differences between setups use a paired bootstrap, because every setup judged the same 419 comparisons.

## Results by judge setup

| Setup | Same verdict when swapped | Right, given consistent | Right, all 419 |
| --- | --- | --- | --- |
| GPT-4@Metrics_Reference | 91.6% (88.6% to 93.9%) | 90.6% (87.3% to 93.2%) | 83.1% (79.2% to 86.3%) |
| GPT-4@Swap_CoT | 98.1% (96.3% to 99.0%) | 84.4% (80.6% to 87.6%) | 82.8% (78.9% to 86.1%) |
| GPT-4@Swap | 96.4% (94.2% to 97.8%) | 85.1% (81.4% to 88.3%) | 82.1% (78.1% to 85.5%) |
| GPT-4@Metrics | 90.9% (87.8% to 93.3%) | 89.2% (85.7% to 92.0%) | 81.1% (77.1% to 84.6%) |
| GPT-4@Reference | 90.7% (87.5% to 93.1%) | 89.5% (86.0% to 92.2%) | 81.1% (77.1% to 84.6%) |
| GPT-4@Vanilla | 92.8% (90.0% to 94.9%) | 87.1% (83.5% to 90.1%) | 80.9% (76.9% to 84.4%) |
| GPT-4@CoT | 89.3% (85.9% to 91.9%) | 85.0% (81.1% to 88.3%) | 75.9% (71.6% to 79.7%) |
| GPT-4@Vanilla_NoRules | 91.2% (88.1% to 93.5%) | 79.1% (74.7% to 82.8%) | 72.1% (67.6% to 76.2%) |
| PaLM2@Metrics_Reference | 74.9% (70.6% to 78.9%) | 83.4% (78.9% to 87.1%) | 62.5% (57.8% to 67.0%) |
| PaLM2@Swap | 87.4% (83.8% to 90.2%) | 71.6% (66.8% to 76.0%) | 62.5% (57.8% to 67.0%) |
| PaLM2@Reference | 72.6% (68.1% to 76.6%) | 80.6% (75.8% to 84.6%) | 58.5% (53.7% to 63.1%) |
| PaLM2@Metrics | 70.4% (65.9% to 74.6%) | 80.3% (75.4% to 84.5%) | 56.6% (51.8% to 61.2%) |
| PaLM2@Swap_CoT | 82.6% (78.7% to 85.9%) | 68.2% (63.1% to 72.9%) | 56.3% (51.5% to 61.0%) |
| PaLM2@Vanilla | 71.6% (67.1% to 75.7%) | 78.3% (73.3% to 82.6%) | 56.1% (51.3% to 60.8%) |
| PaLM2@Vanilla_NoRules | 74.7% (70.3% to 78.6%) | 70.6% (65.3% to 75.4%) | 52.7% (48.0% to 57.5%) |

## What this shows

- **Order sensitivity is not one number.** GPT-4 with the plain prompt flipped on 7.2% of comparisons, PaLM 2 on 28.4%. MT-Bench gave 15.8% for GPT-4 on a different task with a different prompt, so the three figures are not a trend, they are three measurements. Prompts that ask for both orders (the `Swap` setups) flipped less: 3.6% and 1.9% for GPT-4.
- **Counting flips as failures changes the picture.** GPT-4's plain prompt is right on 87.1% of the verdicts that held, but on 80.9% of all comparisons once flipped ones count against it.
- **The easy subset hides the hard ones.** On the natural subset GPT-4's plain prompt is right on 97.9% of consistent verdicts; on the adversarial subsets it is 79.5% to 88.5% (46 to 134 comparisons each, so those intervals are wide).
- **Some prompt choices matter and some are noise.** Giving the judge the rules adds 8.8 points over the same prompt without them (paired 95% interval +6.0 to +11.9). The best-looking extras, metrics plus reference (+2.1, interval -0.2 to +4.5) and swap plus chain of thought (+1.9, interval -1.0 to +4.8), cannot be told apart from the plain prompt with 419 comparisons.
- **Kappa does not apply here.** Every gold label is "first", so Cohen's kappa is 0 by construction however accurate the judge is (`judgemeter.agreement` returns agreement 87.1% and kappa 0.000 for GPT-4's plain prompt). Read the agreement, and use kappa when the human labels vary.

## Limits

- This is not a replication of the MT-Bench kappa result: LLMBar has one objective gold label per item and no human-against-human comparison, so there is no ceiling to compare the judge with.
- 419 comparisons, 46 to 134 per subset. The results are for the GPT-4 and PaLM 2 versions and the prompts in the LLMBar paper, not for current models.
- Nothing was re-run: the verdicts come from the packaged dataset, and the random labels on flipped rows are the dataset authors' choice. The packaged copy has no licence stated, which is why it is not bundled; the original LLMBar is MIT-licensed.
