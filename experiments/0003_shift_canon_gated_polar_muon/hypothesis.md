# Experiment 0003: Shift-Canon + Per-Head Gated Attention + 4-Step Polar Muon

- **Category:** Architecture + Optimizer
- **Parent:** `0002_untied_canon_muon` (`4.03x` M_flops)
- **Changes:**
  1. **Zero-Overhead Causal Shift-Canon**: Replaces `nn.Conv1d` with exact 4-tap left-shifted elementwise mix, saving `+6.34M FLOPs/tok` and boosting MPS throughput.
  2. **Per-Head Gated Attention**: Lightweight `D -> n_head` sigmoid gate after SDPA to suppress attention sinks at ~0 FLOPs.
  3. **4-Step Polar-Express Newton-Schulz + Stronger Decoupled LRs**: Cuts optimizer FLOPs by 20% (`28.2G -> 22.6G/step`) while pushing `wte=0.04`, `head=0.008`, `muon=0.045`.
- **Expected Gain:** Lower FLOPs/tok + faster convergence should push `M(FLOPs)` past **4.5x–5.0x**.
