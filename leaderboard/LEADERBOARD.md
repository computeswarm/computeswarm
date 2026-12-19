# Open Compute Multipliers Leaderboard

> **Tier:** `fast` | **Baseline:** `0000_baseline_gpt2` (`val_loss = 6.2238`, `val_bpb = 1.9405`)  
> **Harness SHA-256:** `273dd09bde6e0c54` | **Updated:** 2026-12-19 19:22 UTC

**Primary Metric — `M(FLOPs)`:** Exact ratio of `FlopCounterMode` training FLOPs required by the baseline vs. the candidate to reach the baseline's final validation loss (`L*`). Higher is better (`2.00x` = half the compute).

| Rank | Experiment | M(FLOPs) | M(Tokens) | M(Time) | Val Loss | Val BPB | Params | FLOPs/tok | Time | SHA |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `0003_shift_canon_gated_polar_muon` | **4.16x** | **4.26x** | **3.07x** | 5.3788 | 1.6771 | 30.49M | 113.9M | 82.6s | `8de8a6f58457` |
| 2 | `0002_untied_canon_muon` | **4.03x** | **4.39x** | **3.16x** | 5.3433 | 1.6660 | 30.49M | 120.9M | 83.3s | `4f01a3bee9d2` |
| 3 | `0001_modern_muon_resformer` | **3.77x** | **3.88x** | **2.94x** | 5.4304 | 1.6931 | 17.60M | 114.5M | 79.1s | `7da2e71d9234` |
| 4 | `0000_baseline_gpt2` | **1.00x** | **1.00x** | **1.00x** | 6.2238 | 1.9405 | 17.68M | 111.1M | 59.6s | `dbbdbaf181dc` |
