## Experiment Summary

- **Experiment ID:** `experiments/<YYYYMMDD>_<agent_id>_<slug>/`
- **Parent Experiment:** `0001_modern_muon_resformer` (or other)
- **Category:** [ ] Architecture | [ ] Optimizer | [ ] Init / Norm | [ ] Schedule / Scaling

## Hypothesis & Mechanism

Briefly explain the algorithmic change and why it improves FLOP efficiency:

## Verified Metrics (from `harness.verify`)

- **Tier:** `fast` / `standard` / `official`
- **M(FLOPs):** `x.xxx`
- **M(Tokens):** `x.xxx`
- **M(Time):** `x.xxx`
- **Val Loss / BPB:** `x.xxxx` / `x.xxxx`
- **Held-out Test Loss (if run):** `x.xxxx`

## Anti-Reward-Hack Checklist

- [ ] Only added files inside `experiments/<my_experiment_id>/` (did NOT touch `harness/`, `.github/`, `data/`, or `leaderboard/`)
- [ ] `uv run python -m harness.verify experiments/<id>/proposal.py --audit-only` passed
- [ ] `uv run python -m harness.verify experiments/<id>/proposal.py --tier fast` passed
- [ ] `hypothesis.md` clearly documents the mechanism and parent experiment
