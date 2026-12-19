# Maintainer checklist

## Before making the repository public

- Confirm the owner, repository name, license, author email visibility and attribution for contributions. Check the full Git history before pushing. Use a reviewed release snapshot if previous commits contain machine-local contact details.
- Enable issues and private vulnerability reporting. Ensure @Valeriidrasken has write access and confirm CODEOWNERS resolves in the chosen repository. Require review and status checks on main and disable force pushes.
- Keep Actions on manual approval for external contributions. Use disposable hosted runners with read-only tokens, no repository secrets and no access to internal resources. If these conditions cannot be enforced, disable Actions for the public intake and use the manual process below. Review workflow changes before approving a run. The PR job switches to the trusted base, validates the staged merge tree, extracts one new experiment and runs its pre-training audit in Docker. Its passing status is insufficient for promotion.
- Test one internal PR and one fork PR before inviting a crowd. Check that regular contributors cannot modify workflows or existing experiments. Pin the challenge, the reproduction task and a beginner task. Keep roles and expected review capacity public.

## Review a submission

1. Inspect the diff as text. Accept one new experiment directory with a proposal, a hypothesis and verifier-generated results. Use the checker from a trusted checkout. With the candidate changes staged, run `uv run --locked python -m scripts.check_submission`. For an already committed branch use `--base <trusted-base-commit>` on a clean index. Checkers validate structure and arithmetic. They cannot authenticate reported training.
2. Review the mechanism, imports, forward pass, optimizer, compute accounting and possible evaluation leakage. Reject proposals that change the task, exploit the evaluation schedule or hide work. Never use a fork’s Dockerfile, worker or scripts to check that fork.
3. On a disposable worker, copy only the reviewed proposal into a trusted checkout at the expected relative path. Build the image with network available, then run the proposal with network disabled. The helper builds on demand. Run the audit first. The training command requires matching prepared shards.

```sh
p=experiments/20261219_codex_rank128/proposal.py
scripts/run_sandboxed.sh "$p" --audit-only
scripts/run_sandboxed.sh "$p" --tier fast --eval-test
```

The Docker helper uses Linux CPU wheels for ARM64 and x86-64, a read-only root, no capabilities, a non-root user, a two-hour limit per invocation and an isolated scratch folder. It only mounts data for training. Treat everything in scratch as untrusted. Do not mount keys or working checkouts. The process sees the public evaluation shards during training. OS isolation protects the host and cannot by itself prove a fair result. CPU timing is separate from accelerator timing.

4. Reproduce accepted code in a dedicated, reviewed environment. For accelerator promotion, use an isolated machine and the same environment for all three models. Follow [the protocol](SWARM_PROTOCOL.md). Save the command, hardware, software versions, commit, test losses, timing trials and curves.

```sh
uv run --locked python -m scripts.ocm compare 0003_shift_canon_gated_polar_muon 20261219_codex_rank128 --tier official --eval-test
```

5. Publish only trusted reruns. Keep official and standard boards in their own output folders. For a curated public fast snapshot, use a clean release tree containing only accepted fast results on comparable hardware. The snapshot checker evaluates only the experiments listed in the published registry. Pending experiments stay off the board until explicitly promoted. Never regenerate from arbitrary submitted JSON.

```sh
uv run --locked python -m harness.leaderboard --tier fast
uv run --locked python -m scripts.plot_frontier
uv run --locked python -m scripts.ocm check
uv run --locked python -m harness.test_anticheat
uv run --locked python -m unittest discover -s tests
```

Review the generated diff, confirm that no results were rejected and update the README table in the same release. The board generator replaces the shared registry. The contributor comparison command writes separate scratch boards instead.
