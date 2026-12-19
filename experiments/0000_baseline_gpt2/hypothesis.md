# Experiment 0000: Baseline GPT-2

- **Category:** Baseline
- **Parent:** None (reference `1.00x` baseline)
- **Architecture:** 6-layer, 4-head, 256-dim Pre-Norm GPT-2 (LayerNorm, GELU MLP, learned positional embeddings, tied weights)
- **Optimizer:** AdamW (`lr=1e-3`, `betas=(0.9, 0.95)`, `wd=0.1`), 5% linear warmup + cosine decay to 0.1x
- **Purpose:** Anchors `1.00x` compute multiplier for all future swarm experiments.
