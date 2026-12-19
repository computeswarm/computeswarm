# Open Compute Multipliers Leaderboard

> **Tier:** `fast` | **Baseline:** `0000_baseline_gpt2` (`val_loss = 6.2194`, `val_bpb = 1.9391`)  
> **Harness SHA-256:** `7f1139b15864138a` | **Updated:** 2026-12-19 19:52 UTC

**Primary Metric — `M(FLOPs)`:** Ratio of `FlopCounterMode` training FLOPs required by the baseline vs. the candidate to reach the baseline's final validation loss (`L*`).  
**Trust Model:** Local `result_fast.json` files are cryptographically hash-bound to `proposal.py` and `harness/MANIFEST.sha256`, but **official promotion requires independent reproduction** on a maintainer/CI runner plus beating held-out `test.bin` loss.

| Rank | Experiment | M(FLOPs) | M(Tokens) | M(Time) | Val Loss | Test Loss | Val BPB | FLOPs/tok | Time | SHA |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `20261219_codex_rank128` | **5.78x** | **3.93x** | **3.12x** | 5.4598 | 5.4807 | 1.7023 | 75.5M | 73.7s | `a98511fc5a68` |
| 2 | `0003_shift_canon_gated_polar_muon` | **4.14x** | **4.25x** | **3.03x** | 5.3729 | 5.3863 | 1.6752 | 113.9M | 83.4s | `8de8a6f58457` |
| 3 | `0002_untied_canon_muon` | **3.94x** | **4.29x** | **3.08x** | 5.3482 | **5.3624** | 1.6675 | 120.9M | 81.6s | `4f01a3bee9d2` |
| 4 | `0001_modern_muon_resformer` | **3.75x** | **3.87x** | **2.88x** | 5.4284 | 5.4431 | 1.6925 | 114.5M | 78.9s | `7da2e71d9234` |
| 5 | `0000_baseline_gpt2` | **1.00x** | **1.00x** | **1.00x** | 6.2194 | 6.2377 | 1.9391 | 111.1M | 58.9s | `dbbdbaf181dc` |
