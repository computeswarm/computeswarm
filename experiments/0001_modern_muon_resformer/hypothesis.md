# Experiment 0001: Modern ResFormer + Muon + Cautious Weight Decay

- **Category:** Architecture + Optimizer + Schedule (Stacked Seed Champion)
- **Parent:** `0000_baseline_gpt2`
- **Changes:**
  1. **RoPE + RMSNorm + QK-Norm**: Stabilizes attention logits and removes learned absolute positional embeddings.
  2. **ReLU² MLP**: Sparser activation with 2 linear projections (same FLOPs as GELU, faster than SwiGLU).
  3. **Value Residual Learning (ResFormer) + U-Net Skips + `x0` Residual Mixing**: Improves gradient flow and information retention across depth at ~0 extra FLOPs.
  4. **Zero-Init Residual Projections + Logit Softcapping (`30 * tanh(x / 30)`)**: Clean identity initialization at step 0 and bounded logits.
  5. **Muon Optimizer + Cautious Weight Decay + WSD Schedule**: Orthogonalized Nesterov momentum (Newton-Schulz) on 2D hidden matrices, CWD only decaying aligned weights, and Warmup-Stable-Decay schedule.
- **Expected Mechanism:** Orthogonalized updates + superior residual topology + stable QK norms should allow a 2.5x higher effective learning rate and compound into a >1.5x–2.5x FLOP compute multiplier.
