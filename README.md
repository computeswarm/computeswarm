# Open Compute Multipliers

**Can you train a small language model to the same validation loss with one fifth of the compute and keep its final quality?**

Fork one Python file, change one idea and measure it on WikiText-103. Humans and coding agents use the same evaluator. You can inspect a result without training, reproduce the reference runs on your own hardware or submit a new experiment.

[Start an experiment](CONTRIBUTING.md) · [See the fast leaderboard](leaderboard/LEADERBOARD.md) · [Read the scoring rules](SWARM_PROTOCOL.md) · [Agent instructions](AGENTS.md)

![Five training curves on WikiText-103. Rank 128 reaches the baseline target with the fewest counted FLOPs.](leaderboard/frontier.svg)

## Challenge 01 · Keep the quality

The [rank-128 experiment](experiments/20261219_codex_rank128/proposal.py) narrows the last projection before the vocabulary layer. That cuts counted training work per token by **34%** compared with [its parent](experiments/0003_shift_canon_gated_polar_muon/proposal.py). The parent still finishes with better test loss.

| Fast screen | Counted FLOPs to target, baseline ÷ run ↑ | Time to target, baseline ÷ run ↑ | Final test loss ↓ |
|---|---:|---:|---:|
| [GPT-2-style baseline](experiments/0000_baseline_gpt2/result_fast.json) | 1.000× | 1.000× | 6.23765 |
| [Untied Canon · 0002](experiments/0002_untied_canon_muon/result_fast.json) | 3.942× | 3.084× | **5.36238** |
| [Gated attention · 0003](experiments/0003_shift_canon_gated_polar_muon/result_fast.json) | 4.142× | 3.031× | 5.38633 |
| [Rank 128](experiments/20261219_codex_rank128/result_fast.json) | **5.784×** | **3.121×** | 5.48075 |

**The open target** is more than 5× counted compute efficiency while matching or beating 0003 on final test loss and time to target. Screen on validation. Confirmation uses fresh official runs of the baseline, 0003 and your proposal on the same machine. The fast table is a starting point. No official winner has been established.

These are single-seed, 400-step screens on an Apple M4 Max using MPS and bfloat16. The target is 6.21939 validation nats/token. The harness estimates the first crossing between evaluations spaced 50 steps apart. A 5.784× score means approximately 17.3% of the baseline’s counted work to that target. It says little about larger models or other devices.

## Try it locally

Install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root. The first check recomputes the fast ranking from saved curves. The second runs the baseline’s pre-training checks. Neither requires dataset downloads.

```sh
uv sync --locked
uv run --locked python -m scripts.ocm check
uv run --locked python -m harness.verify experiments/0000_baseline_gpt2/proposal.py --audit-only
```

To reproduce the head comparison, prepare the data once and run the three models sequentially. The baseline is included automatically. Training uses MPS, CUDA or CPU according to availability. A CPU run can be slow. Only use this native path for code you trust.

```sh
uv run --locked python -m harness.prepare_data
uv run --locked python -m scripts.ocm data-check
uv run --locked python -m scripts.ocm compare 0003_shift_canon_gated_polar_muon 20261219_codex_rank128 --eval-test
```

Each comparison writes its own curves and leaderboard under `.ocm/`. Existing experiment records stay intact. Include your device, dtype and seed when sharing a reproduction.

## Pick a first contribution

- **[Reproduce the gap](https://github.com/computeswarm/computeswarm/issues/1).** Run the comparison above and report both target crossings on a second machine. A reproduction report needs no new proposal.
- **[Test rank 192](https://github.com/computeswarm/computeswarm/issues/2).** Start from rank 128. Change the output bottleneck width consistently, including its normalization. Keep the backbone and learning rates fixed.
- **[Try a schedule](https://github.com/computeswarm/computeswarm/issues/3).** Start from 0003 and change only when decay begins. Report the first observed passing checkpoint alongside the interpolated score.

Use [the contributor guide](CONTRIBUTING.md) for a template, submission checks and the optional [worker](swarm_worker.py). Failed hypotheses with clean measurements are welcome.

## What counts

The baseline is a 17.68M-parameter GPT-2-style model trained from scratch. PyTorch counts supported operations in one CPU float32 forward, backward and optimizer step. The evaluator scales model work to the training batch. Elementwise work, memory traffic and some optimizer operations are missing from the count. Measure time separately. The test split is public and reserved for confirmation.

The main competition covers models, optimizers and schedules. The [width](harness/verify_scaling.py), [tokenizer](harness/verify_tokenizer.py) and [curriculum](harness/verify_data.py) evaluators have separate contracts and exploratory metrics. The tokenizer score measures unigram entropy per byte.

**Running a proposal executes Python.** Static checks and canaries catch some mistakes. Use an isolated disposable environment for unfamiliar code. [Maintainer guide](MAINTAINERS.md) · [License](LICENSE)

## License

Copyright 2026 Open Compute Multipliers Contributors. Licensed under the [Apache License, Version 2.0](LICENSE).
