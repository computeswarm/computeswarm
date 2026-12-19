# Experiment 0002: Untied Zero-Init Head + Decoupled Embed LR + Causal Canon Conv

- **Category:** Architecture + Optimizer + Initialization
- **Parent:** `0001_modern_muon_resformer` (`3.77x` M_flops)
- **Changes:**
  1. **Untied Embeddings + Zero-Init `lm_head`** (30.5M params <= 35M cap): eliminates gradient conflict between input token lookup and output vocabulary projection while initializing logits at exact uniform entropy.
  2. **Decoupled Per-Group LRs & Muon Momentum Warmup**: separate AdamW LRs for `wte` (`0.02`), `lm_head` (`0.005`), and scalars (`0.01`) with `beta1=0.8`, plus Muon `lr=0.035` warming momentum from `0.85 -> 0.95`.
  3. **Causal Depthwise Conv1d ("Canon Layer", k=4)**: left-padded depthwise conv before attention and MLP for local n-gram mixing at <0.2% extra FLOPs.
- **Expected Gain:** Faster early representation learning + local context mixing should push `M(FLOPs)` well past `4.5x`.
