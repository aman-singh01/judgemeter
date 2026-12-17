# judgemeter

[![CI](https://github.com/aman-singh01/judgemeter/actions/workflows/ci.yml/badge.svg)](https://github.com/aman-singh01/judgemeter/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/judgemeter)](https://pypi.org/project/judgemeter/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

Measure how far an LLM judge can be trusted before you rely on its scores.

**[Try it in your browser](https://aman-singh01.github.io/judgemeter/)**: paste a CSV and get the same checks without installing anything. Your data stays in your browser.

LLM-as-a-judge is everywhere in evaluation pipelines, but the judge itself is rarely checked. judgemeter answers three questions about any judge, whatever framework or model it uses:

| Check | Question it answers |
| --- | --- |
| **Human agreement** | Does the judge label things the way people do? (Cohen's kappa, with a confidence interval) |
| **Position bias** | Does the judge's pick change when only the order of the answers changes? |
| **Self-consistency** | Does the judge give the same answer when asked the same thing again? |

It has no dependencies and works with any judge you can wrap in a Python function.

## What it found on real data

![GPT-4 vs expert agreement and order-flip rate on MT-Bench](examples/mt_bench/mtbench_chart.png)

- **MT-Bench, 3,355 expert votes:** GPT-4 agreed with experts about as well as experts agree with each other (kappa 0.48 vs 0.47, overlapping 95% intervals), but 15.8% of its verdicts flipped when the two answers were swapped.
- **LLMBar, 419 comparisons with one objectively correct answer:** the flip rate was 7.2% for GPT-4 with a plain prompt and 28.4% for PaLM 2. How much a judge is moved by answer order depends on the judge, the prompt and the data, so measure it for your own setup.

Write-ups: [MT-Bench](examples/mt_bench), [where GPT-4's order flips happen](examples/mt_bench/where_gpt4_flips.md) and [LLMBar](examples/llmbar).

## Install

```bash
pip install judgemeter
```

If the `judgemeter` command is not found (common on Windows, where the scripts folder is not on `PATH`), run it as `python -m judgemeter` instead.

## Quick start

### Agreement with human labels

```python
from judgemeter import agreement

judge = ["pass", "fail", "pass", "pass", "fail", "pass"]
human = ["pass", "fail", "fail", "pass", "fail", "pass"]

result = agreement(judge, human, bootstrap=1000)
print(result.kappa, result.kappa_ci, result.interpretation)
# 0.667 (0.0, 1.0) substantial
```

For ordinal scores (for example 1 to 5), use weighted kappa so near misses count less than big misses:

```python
agreement(judge_scores, human_scores, weights="quadratic")
agreement(judge, human, labels=["bad", "ok", "good"], weights="linear")
```

`result.disagreements` lists the item indexes where the judge and the human differ, which is usually the most useful thing to read next.

### Position bias

Wrap your judge as a function that takes the candidates in the order shown and returns the index of the one it picks:

```python
from judgemeter import position_bias


def my_judge(candidates):
    prompt = build_prompt(question, candidates)  # your prompt
    reply = call_llm(prompt)  # your model
    return parse_choice(reply)  # 0, 1, ...


result = position_bias(my_judge, dataset_of_answer_pairs)
print(result.consistency)  # 1.0 = same winner in every ordering
print(result.first_position_win_rate)  # vs result.expected_first_position_rate
print(result.p_value)  # exact binomial test against chance
```

Each set of candidates is shown in every cyclic order (A-B and B-A for pairs), so every candidate appears once in each position. A judge that ignores order scores a consistency of 1.0. A judge that always picks the first answer scores 1/n and wins 100% of the time from the first position.

### Self-consistency

```python
from judgemeter import self_consistency_many

report = self_consistency_many(lambda item: my_grader(item), items, runs=5)
print(report.agreement, report.stable_share, report.unstable_items)
```

### One report

```python
from judgemeter import ReliabilityReport

report = ReliabilityReport(
    judge_name="my judge",
    agreement=agreement_result,
    position=position_result,
    consistency=consistency_report,
)
print(report.to_markdown())  # or report.to_json()
```

```
## Judge reliability: simulated judge

### Agreement with human labels

| Metric | Value |
| --- | --- |
| Items | 200 |
| Percent agreement | 92.0% |
| Cohen's kappa | 0.836 (95% CI 0.754 to 0.908) |
| Interpretation | almost perfect |

### Position bias

| Metric | Value |
| --- | --- |
| Items | 100 (200 comparisons) |
| Mean consistency across orderings | 82.5% |
| Items with the same winner in every ordering | 65.0% |
| First-position win rate | 67.5% (chance: 50.0%) |
| p-value vs chance | < 0.001 |

### Self-consistency

| Metric | Value |
| --- | --- |
| Items | 50 |
| Mean agreement across repeated runs | 92.8% |
| Items with identical answers every run | 76.0% |
```

That output comes from [`examples/demo.py`](examples/demo.py), which simulates a judge that agrees with humans most of the time but picks the first answer on close calls. Run it with `python examples/demo.py`; no API key needed.

### Stability versus position bias

A judge can give the same answer every run and still be swayed by the order of the answers. When a report holds both position bias and self-consistency, `ReliabilityReport` also runs `stability_bias_check()`. It flags a judge whose mean agreement across runs is above 95% while its first-position win rate is more than 10 points from chance. The thresholds follow Norman, Rivera and Hughes (2026), [Reliability without Validity](https://arxiv.org/abs/2606.19544). That paper measures test-retest reliability with its own statistic, so treat this as a close proxy, not an exact replication.

```python
from judgemeter import stability_bias_check

check = stability_bias_check(position_result, consistency_report)
print(check.flagged, check.stability, check.bias)
```

## GitHub Action

Fail a pull request when the judge stops matching your human labels:

```yaml
- uses: actions/checkout@v4
- uses: aman-singh01/judgemeter@main
  with:
    csv: evals/labels.csv
    judge: judge_label
    human: human_label
    min-kappa: "0.6"
```

The report appears in the job summary. Needs a released judgemeter on PyPI.

## Use results from promptfoo or DeepEval

If your judge already runs inside promptfoo or DeepEval, you don't need to call it again. Load its verdicts, pair them with human labels by item id, and measure agreement.

```python
import judgemeter as jm

# promptfoo: the file written by `promptfoo eval -o results.json`.
# Use one assertion (its metric name or type, e.g. your llm-rubric judge);
# items are keyed by the test description, or by a test variable via id_var.
records = jm.load_promptfoo("results.json", assertion="llm-rubric", id_var="id")

# DeepEval: the EvaluationResult from deepeval.evaluate(), or a saved test run.
# records = jm.from_deepeval(result, "Correctness [GEval]")

human = {"q1": "pass", "q2": "fail", "q3": "pass"}
pairs = jm.align(records, human)
print(jm.agreement(pairs.judge, pairs.human, bootstrap=1000))
print("No human label:", pairs.missing_human, "No judge verdict:", pairs.no_verdict)
```

The judge label is the tool's own pass/fail by default. To label by score instead, pass `labeler=jm.threshold_labeler(0.7)`. For ordinal labels and weighted kappa, use `labeler=jm.bin_labeler([0.4, 0.7], ["bad", "ok", "good"])`. Items missing on either side, or without a verdict (for example a metric that errored), are listed rather than silently dropped.

The same works from the command line, with human labels in a CSV (`id,label` columns by default):

```bash
judgemeter promptfoo results.json --assertion llm-rubric --id-var id --human labels.csv
judgemeter deepeval test_run.json --metric "Correctness [GEval]" --human labels.csv --threshold 0.7
```

## Case studies

- [`examples/mt_bench`](examples/mt_bench) runs judgemeter on 3,355 expert votes from the MT-Bench human judgments dataset. GPT-4 agrees with experts about as well as experts agree with each other (kappa 0.48 vs 0.47, overlapping 95% intervals), but about one verdict in six flips when the two answers are swapped. The chart is at the top of this page.
- [`examples/llmbar`](examples/llmbar) repeats the order check on LLMBar, where each comparison has one objectively correct answer. GPT-4 and PaLM 2 flipped on 7.2% and 28.4% of comparisons, so the rate is not a constant. It is not a repeat of the agreement result, because LLMBar has no human-against-human comparison.

## What to do with a low kappa

A low kappa tells you the judge's labels do not line up with your human labels. It does not say why. Work through these in order:

1. **Read `result.disagreements` first.** Open ten or so of the items where the judge and the human differ. Often the human labels are inconsistent, or the rubric is vague enough that two people would also disagree.
2. **Compare against human-to-human agreement.** If two of your annotators only reach a kappa of 0.5, a judge at 0.48 is doing about as well as a person (the MT-Bench case study shows this). Collect a second human label on a sample before blaming the judge.
3. **Check the kappa is not a base-rate artifact.** If 95% of items are "pass", kappa can look low even when raw agreement is high. Compare `result.percent_agreement` with `kappa` and look at the label counts.
4. **Run `position_bias` and `self_consistency_many`.** A judge that flips with answer order, or changes its answer between runs, will drag agreement down on its own. Fix those first, for example by judging both orders and keeping only the verdicts that match.
5. **Tighten the rubric, then re-measure.** Add one or two worked examples for the cases where the judge and humans disagree, rerun on the same items, and compare the new kappa and its confidence interval with the old one.
6. **Use a stronger judge or keep a human in the loop** for the categories where agreement stays low. judgemeter will show you which ones.

## Command line

Check a labelled CSV, for example in CI:

```bash
judgemeter agreement examples/labels.csv --judge judge_label --human human_label

# Order bias and run-to-run stability, from CSVs of repeated judgements
judgemeter position orderings.csv --consistency runs.csv   # columns: item,first,winner / item,answer
```

```
Items:             200
Percent agreement: 92.0%
Cohen's kappa:     0.836 (almost perfect), 95% CI 0.754 to 0.908
```

| Option | Description |
| --- | --- |
| `--weights linear\|quadratic` | Weighted kappa for ordinal labels |
| `--labels bad,ok,good` | Label order for weighted kappa |
| `--bootstrap N` | Resamples for the confidence interval (default 1000, `0` to skip) |
| `--format text\|markdown\|json` | Output format |
| `--min-kappa 0.6` | Exit with status 1 if kappa is below the value |

The `promptfoo` and `deepeval` commands take the same options, plus `--human` (labels CSV), `--id-col`, `--label-col` and `--threshold`. The `promptfoo` command also takes `--assertion`, `--id-var`, `--prompt-idx` and `--provider`, and the `deepeval` command takes `--metric` and `--id-field`.

Rows with an empty judge or human label are skipped and counted.

## How the numbers are computed

- **Cohen's kappa** is `1 - observed_disagreement / expected_disagreement`, with disagreement weights of 0/1 (unweighted), `|i-j|/(k-1)` (linear) or its square (quadratic). Results match `sklearn.metrics.cohen_kappa_score`. Kappa is undefined (`nan`) when both raters used a single, identical label for every item.
- **Confidence interval** is a percentile bootstrap over items. It is seeded, so results are reproducible.
- **Interpretation** uses the Landis & Koch (1977) bands: slight, fair, moderate, substantial, almost perfect.
- **Position p-value** is an exact two-sided binomial test of first-position wins against `1/n`. It is only reported when every item has the same number of candidates.
- **Self-consistency entropy** is normalised to 0 (always the same answer) to 1 (answers split evenly).

## Development

```bash
git clone https://github.com/aman-singh01/judgemeter
cd judgemeter
pip install -e ".[dev]"
pytest --cov=judgemeter
ruff check . && ruff format --check .
```

## Limitations

- **Small samples give wide intervals.** With a few dozen items the bootstrap confidence interval is very wide, as in the 6-item quick start (`0.0 to 1.0`). Report the interval, not just the kappa.
- **Kappa depends on label balance.** Heavily skewed labels can give a low kappa with high raw agreement. Read both numbers. If every human label (or every judge label) is the same class, kappa is 0 by construction. Since 0.3.1 the result carries a warning saying so.
- **Human labels are the reference, not the truth.** judgemeter measures agreement with the labels you give it. If those labels are noisy, the result is noisy.
- **Position bias covers answer order only.** It does not test other known judge biases such as preferring longer answers or preferring the judge model's own outputs.
- **The position p-value needs equal candidate counts.** It is only reported when every item has the same number of candidates.
- **Self-consistency depends on your settings.** At temperature 0 many models repeat themselves, so a high score there says little about the same judge at a higher temperature.
- **The demo is simulated.** `examples/demo.py` shows what the report looks like; its numbers are not a measurement of any real model. The two case studies are the real-data examples: MT-Bench with one judge, and LLMBar with two judges under 15 prompts.
- **You supply the judge wrapper.** judgemeter does not see your prompts or model settings, so a result applies only to the judge as you wrapped it.

## Roadmap

- Async judges, so orderings and repeats run concurrently
- Krippendorff's alpha for more than two raters
- Adapters for more eval frameworks (Ragas, Inspect, Opik)

## License

MIT
