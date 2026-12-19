# Rank-128 vocabulary readout

Parent `0003_shift_canon_gated_polar_muon` (4.158× fast).

The 50,304-way dense readout accounts for about 77M counted training FLOPs per token. Project 256 channels to 128 and normalize before the zero-initialized head to preserve input scale. Keep the backbone, optimizer rules and schedule fixed. The new projection uses the parent's hidden-matrix rule.

Expect about one third fewer counted FLOPs per token. If reaching the target takes under 1.5× as many tokens, this should beat the parent. Watch for worse final loss from the lower rank and limited time savings from full-vocabulary softmax.

## Observations

One seed (1337), M4 Max MPS, bfloat16. The fast score rose from 4.158× to 5.758× at loss 6.22383. Fast final validation loss increased from 5.37881 to 5.46952. The fast candidate did not use test evaluation.

On standard, at target 5.68898, the parent scored 4.186× and rank 128 scored 4.993×. This corresponds to about 16% fewer counted FLOPs and 15% more training time to target. These crossings are log-linear estimates between checkpoints. Without interpolation, the first observed passes were 279.85T counted FLOPs for the parent at step 300 and 247.22T for rank 128 at step 400.

Final standard test loss rose from 4.83998 to 4.90726. This is a compute-efficiency result only. It fails the protocol's test-loss promotion criterion. A useful follow-up would compare intermediate ranks at matched compute with a second seed and a separately tuned learning rate control.
