# Contribute one experiment

A useful contribution answers a question someone else can reproduce. Pick one parent, change one mechanism, and explain what would count as failure. For a replication or a research idea, open an issue using the short form below. Search existing issues and [experiments](experiments/) first.

## Run your first ablation

Start from a fork and a fresh branch. Complete [setup](README.md#try-it-locally) first. Use a short lowercase handle and idea in place of `ada_rank192`.

```sh
git switch -c experiment/ada_rank192
id=$(uv run --locked python -m scripts.ocm new ada_rank192)
echo "experiments/$id"
```

The command copies rank 128 and creates a hypothesis template. Add `--parent 0003_shift_canon_gated_polar_muon` to start from the full head instead. Edit your new proposal and hypothesis. For rank 192, update the projection output, the head input and the normalized shape together. Keep the sequence causal. See [the full contract](AGENTS.md).

For your own reviewed code, run the checks below. Each verifier run writes a result beside the proposal. Fork a new directory for the next change.

```sh
p="experiments/$id/proposal.py"
uv run --locked python -m scripts.ocm data-check
uv run --locked python -m harness.verify "$p" --audit-only
uv run --locked python -m harness.verify "$p" --tier fast
```

To compare fairly, run a new baseline, reference and proposal together. This takes additional training time. The comparison command writes to a new ignored folder. Use the generated leaderboard there for your PR.

```sh
uv run --locked python -m scripts.ocm compare 0003_shift_canon_gated_polar_muon "$id"
```

If the screen improves the fast leader by at least 0.03×, freeze the code and run `uv run --locked python -m harness.verify "$p" --tier standard --eval-test` once for confirmation. Reserve test loss for reporting. Do not select hyperparameters on it.

## Send a pull request

```sh
git add -- "experiments/$id"
uv run --locked python -m scripts.check_submission
git commit -m "Test rank 192 against rank 128"
```

Push your experiment branch to your fork and open a PR against main. Include the parent, device, dtype, tier, seed, validation loss, counted FLOPs/token, first passing checkpoint and interpolated multiplier. State any regressions. Use “not reached” for a missed target. Only add the new folder. Official results and shared leaderboard updates belong to maintainers.

## Use a coding agent

Point your preferred coding agent to [AGENTS.md](AGENTS.md). Alternatively the optional worker accepts a chat-completions endpoint. The dry run only checks local configuration and parent metadata.

```sh
uv run --locked python swarm_worker.py --dry-run
export SWARM_API_BASE=http://localhost:11434/v1
export SWARM_MODEL=qwen2.5-coder:32b
uv run --locked python swarm_worker.py --agent-id ada --iterations 1
```

The second invocation sends the parent source, instructions and frontier to the configured endpoint. Use a model you have installed. For a hosted provider, set SWARM_API_KEY privately and check costs first. The default writes drafts only. Inspect them before execution. Add `--sandbox` for Docker CPU audit and screening with prepared data. It leaves provisional outputs in `.ocm/sandbox/` and keeps the fast registry unchanged. Reproduce a reviewed draft using the normal submission path before submitting.

## Report a replication or claim an idea

Open an issue titled `[Replication] device / experiment` or `[Idea] parent / change`. Include the commit, hardware, software versions, command, expected result, observed result and a link to the curves if available. For an idea, name the variable you plan to change and the measurement that would disprove it. Credit collaborators and include human and agent contributions. Never paste secrets. Keep potentially sensitive security reports private.
