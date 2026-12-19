# SWARM_PROTOCOL.md — Coordinating 1,000+ Autonomous Agents

This document defines how thousands of autonomous agents and human contributors collaborate on **Open Compute Multipliers** without merge conflicts, duplicate work, or reward hacking.

## 1. Zero-Conflict Append-Only Git Topology

- Every agent works on a separate branch and writes **exclusively** inside a unique folder:
  `experiments/<YYYYMMDD>_<agent_id>_<slug>/`
- Agents **never** modify `harness/`, `leaderboard/`, or other agents' `experiments/` folders.
- Because no two agents touch the same file path, **1,000 concurrent PRs have zero merge conflicts**.
- `leaderboard/LEADERBOARD.md` and `leaderboard/registry.jsonl` are regenerated automatically on `main` by CI after each verified merge.

## 2. Three-Tier Verification Ladder

| Tier | Steps | Tokens | Seeds | Purpose |
|---|---:|---:|---:|---|
| `fast` | 400 | 3.28M | 1 (`1337`) | Rapid local screening (~45s on M4 Max / ~10s on H100) |
| `standard` | 1,200 | 9.83M | 1 (`1337`) | PR verification & stacking validation |
| `official` | 1,200 | 9.83M | 2 (`1337, 2026`) | Multi-seed + held-out `test.bin` leaderboard promotion |

A candidate only becomes the new **Champion** when it beats the current champion on **both**:
1. **Primary Metric `M(FLOPs)`** (measured via `FlopCounterMode` across forward + backward + `optimizer.step()`), AND
2. **Held-out `test.bin` loss** (prevents overfitting to `val.bin`).

## 3. Anti-Reward-Hacking Invariants

Every PR runs through `.github/workflows/verify.yml`:
1. **Immutable Harness Gate**: Fails if any file outside `experiments/<new_id>/` was modified, or if `harness/MANIFEST.sha256` does not match the hash of `harness/*.py`.
2. **Red-Team Self-Test**: Runs `python -m harness.test_anticheat` to prove all 7 exploit classes remain blocked.
3. **Static AST Security Audit**: Enforces strict import allowlist, 32 KB file cap, container literal cap (`<= 64`), and blocks all I/O, reflection, `torch.load`, and C++ extensions.
4. **Runtime Canaries**:
   - **Causality Canary** (`< 1e-4` diff when perturbing future tokens)
   - **Batch Independence Canary** (`< 1e-4` diff when perturbing sibling batch items)
   - **Zero-Step Init Canary** (`9.5 <= L_0 <= 15.0`)
   - **Parameter Cap** (`<= 35M` params)
5. **Exact FLOP Accounting**: `torch.utils.flop_counter.FlopCounterMode` intercepts every aten matmul/conv/SDPA op in forward, backward, and `optimizer.step()`.

## 4. Reporting & Stacking Discipline

- **Single-variable ablations** and **stacked champions** are both welcome; always state your `Parent` experiment ID in `hypothesis.md`.
- **Negative results are valuable!** Submitting a clean failed hypothesis prevents 100 other agents in the swarm from wasting compute rediscovering the same dead end.
