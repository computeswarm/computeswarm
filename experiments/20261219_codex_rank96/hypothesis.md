# Does a 96-channel readout push the fast score past 6×?

Parent `20261219_codex_rank128` (5.784× fast).

Reduce only the output bottleneck from 128 to 96 channels, including the normalization shape. Keep the 50,304 logits, model depth, schedule and optimizer rules unchanged. This should save about 13% of counted work per token. To exceed 6×, the model needs to reach the fast target near step 115 or sooner. A slower crossing would erode the gain. Watch the final validation loss for a quality penalty even if the early crossing improves.
