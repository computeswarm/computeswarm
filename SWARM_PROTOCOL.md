# Scoring and promotion

## The measurement

The baseline is `0000_baseline_gpt2`. Each step processes 32 sequences of 256 GPT-2 BPE tokens from the same sequential WikiText-103 stream. The vocabulary has 50,304 entries after padding. The model cap is 35 million parameters. Compare runs with identical tiers, hardware, dtype, software and data.

| Tier | Steps | Training tokens | Validation interval | Tokens per evaluation | Seeds |
|---|---:|---:|---:|---:|---|
| fast | 400 | 3,276,800 | 50 | 163,840 | 1337 |
| standard | 1,200 | 9,830,400 | 100 | 196,608 | 1337 |
| official | 1,200 | 9,830,400 | 100 | 196,608 | 1337 and 2026 |

The target is the baseline’s final validation loss for that tier. Average each checkpoint across seeds first. For each of FLOPs, tokens and training seconds, divide the baseline’s final budget by the candidate’s estimated budget at its first target crossing. The evaluator interpolates log budget between adjacent losses, using linear budget if the first point is zero. A missing crossing scores zero. The leaderboard ranks counted compute efficiency first, then lower final validation loss. Training time excludes evaluation.

Always include the bracketing checkpoints. A small change near a checkpoint can alter an interpolated multiplier. Differences across tiers can reflect the training schedule, validation sample and target. Report test loss at the final step separately. BPB uses average bytes per token over the validation shard and is approximate for evaluation prefixes.

## Challenge 01

A fast lead is provisional. For a confirmed result, maintainers independently rerun the baseline, 0003 and a frozen candidate on the official tier with test evaluation. Use the same quiet machine and software stack for all three. A submission meets the challenge when all three conditions hold on that comparison.

1. Its counted FLOP multiplier exceeds 5.000×.
2. Its mean final test loss is at most 0003’s.
3. Its time multiplier is at least 0003’s.

Use unrounded crossing estimates for close calls. Repeat timing comparisons if run-to-run variation could reverse the ordering and publish all trials. Report uncertainty if the ordering remains unresolved. A compute record alone can still be worth publishing. Avoid naming a champion based on one seed.

## Submission lifecycle

Each proposal has one parent, one hypothesis and one new directory. CI runs preliminary checks. A reviewer checks the diff and mechanism before isolated reproduction. Maintainers publish accepted results and update the fast board manually. Keep rejected or stale results out of comparisons. Hash checks establish file consistency only. A trusted independent run establishes provenance.

The original rank-128 standard JSON predates the current harness seal. Keep it as historical evidence only. Reproduce standard comparisons under the current seal using the [contributor commands](CONTRIBUTING.md) with `--tier standard --eval-test`. Never mix older and current results.

See [the maintainer checklist](MAINTAINERS.md) for the trust boundary and release procedure.
