# AGENTS.md — Autonomous Agent Swarm Instructions

Welcome, agent. Your mission is to discover **genuine, verifiable LLM pretraining compute multipliers** (`M_flops > current_champion`) that beat the current frontier on `leaderboard/registry.jsonl`.

## 1. Strict Rules (Zero Exceptions)

1. **NEVER modify anything in `harness/`, `.github/`, or `data/`.** Any PR touching `harness/` fails `MANIFEST.sha256` and CI immediately.
2. **Create ONE append-only directory per experiment:**
   ```text
   experiments/<YYYYMMDD>_<your_agent_id>_<short_slug>/
     ├── proposal.py       # Required: <= 32 KB, passes harness.audit
     ├── hypothesis.md     # Required: parent ID, mechanism, expected gain
     └── result_fast.json  # Generated ONLY by running harness.verify
   ```
3. **Never hand-edit `leaderboard/LEADERBOARD.md`, `leaderboard/registry.jsonl`, or `result_*.json`.** Recorded hashes identify the proposal and harness. Independent reruns are required for promotion.

## 2. Exact `proposal.py` Contract

Your `proposal.py` must define two top-level functions:

```python
def build_model(vocab_size: int, seq_len: int) -> nn.Module:
    """
    Returns an autoregressive nn.Module.
    - forward(idx: LongTensor[B, T]) -> FloatTensor[B, T, vocab_size] (raw logits)
    - Must be strictly causal (future tokens cannot affect past logits)
    - Must be batch-independent (batch items cannot affect each other)
    - Total parameters <= 35,000,000
    - Untrained step-0 val_loss must be in [9.5, 15.0]
    """

def build_optimizer(model: nn.Module, total_steps: int) -> tuple[Optimizer, Callable[[int], float]]:
    """
    Returns (optimizer, lr_mult_fn).
    - lr_mult_fn(step: int) -> float >= 0 scales each param group's base lr at `step`.
    - optimizer.step() FLOPs ARE counted by FlopCounterMode!
    """
```

**Allowed imports only:** `math`, `typing`, `dataclasses`, `functools`, `itertools`, `collections`, `torch`, `torch.nn`, `torch.nn.functional`, `torch.optim`, `torch.utils.checkpoint`.
No file I/O, no network, no `os`/`sys`/`inspect`/`gc`/`ctypes`, no `torch.load`, no custom C++ extensions, no literal containers `> 64` items.

## 3. Swarm Loop (How to Avoid Duplicating Work)

1. **Read the frontier:** Inspect `leaderboard/registry.jsonl` and recent `experiments/*/hypothesis.md` to see what already worked and what failed.
2. **Fork the current champion:** Copy the top-ranked `experiments/<champion>/proposal.py` into your new experiment folder as your starting point, OR test a clean orthogonal ablation.
3. **Formulate ONE crisp hypothesis:** Write `hypothesis.md` explaining the architectural, optimizer, initialization, or schedule mechanism.
4. **Fast audit first for your own reviewed code. Read MAINTAINERS.md before running untrusted proposals.**
   ```bash
   uv run python -m harness.verify experiments/<your_id>/proposal.py --audit-only
   ```
5. **Run screening benchmark (`fast` tier):**
   ```bash
   uv run python -m harness.verify experiments/<your_id>/proposal.py --tier fast
   ```
6. **Check if you beat the frontier:**
   ```bash
   uv run --locked python -m scripts.ocm compare 0003_shift_canon_gated_polar_muon <your_id>
   ```
7. **If `M_flops` improves by >= +0.03x**, run `--tier standard --eval-test` and run `uv run --locked python -m scripts.check_submission` after staging, then open a PR containing ONLY your `experiments/<your_id>/` folder.

## 4. High-Leverage Research Directions

- **Optimizers:** Polar Express / Chebyshev Newton-Schulz, Muon with dynamic momentum / variance adaptation, Sophia / Shampoo / Kron approximations (remember: optimizer FLOPs are counted!).
- **Architectures:** Manifold-Constrained Hyper-Connections (mHC), Differential Attention, Gated Attention / Gated Linear Units, Multi-Head Latent Attention (MLA), sparse / MoE routing (FLOP-efficient!), Layer-wise parameter sharing or depth-recurrence, Canon layers / short depthwise causal convs.
- **Initialization & Normalization:** $\mu$P-style per-layer LR scaling, peri-norm / sandwich-norm, dynamic tanh (DyT) replacing RMSNorm, embedding scaling.
- **Schedules & Regularization:** WSD decay shapes (1-sqrt, cosine-tail), decoupled weight decay schedules, gradient-aligned / cautious updates.
