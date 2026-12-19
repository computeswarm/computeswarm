# Does a modestly wider output projection recover quality?

Parent `20261219_codex_rank128` (5.784× fast).

Increase the normalized vocabulary bottleneck from 128 to 160 channels. Keep all six blocks, the full vocabulary, initialization rules, learning rates and schedule unchanged. This is the midpoint between rank 128 and the proposed rank 192 community experiment.

Expect roughly 13% more counted work per token than the parent, but a smaller loss penalty against the full head. A successful compromise would reach the baseline validation target above 5× while reducing final validation loss by at least 0.02 nats versus rank 128. This is a one-seed screen. Reserve test loss for confirmation.
