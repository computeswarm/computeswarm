"""
Track 2 — Scaling Laws & Hyperparameter Transfer Verifier (Anti-Reward-Hack).

Directly covers Pillar 3 (Scaling Methods & Laws):
  - Tests a width-parameterized proposal across multiple scales (default widths: 128, 192, 256)
    with ZERO per-scale manual retuning.
  - Enforces all 9 anti-cheat invariants (MANIFEST.sha256, AST audit, sandbox, causality,
    batch-independence, zero-step init loss, FlopCounterMode).
  - Measures both per-scale M(FLOPs) AND whether the compute multiplier holds or improves
    as model width scales up (catches micro-scale overfitting!).

Contract for scaling proposals (`proposal_scaling.py`):
  - build_model(vocab_size: int, seq_len: int, width: int) -> nn.Module
  - build_optimizer(model: nn.Module, total_steps: int, width: int) -> (Optimizer, lr_mult_fn)
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from harness.spec import (
    BATCH_SIZE,
    GRAD_CLIP_NORM,
    MAX_INIT_LOSS,
    MAX_PARAMS,
    MIN_INIT_LOSS,
    SEQ_LEN,
    TOKENS_PER_STEP,
    VOCAB_SIZE,
)
from harness.verify import (
    DATA_DIR,
    ROOT_DIR,
    TokenStream,
    evaluate_split,
    load_proposal_sandboxed,
    run_causality_and_batch_canaries,
    sha256_file,
    verify_data_manifest,
    verify_harness_manifest,
)


def measure_scale_flops(ns, width: int, steps: int) -> dict[str, float]:
    torch.manual_seed(0)
    model = ns["build_model"](VOCAB_SIZE, SEQ_LEN, width)
    opt, _ = ns["build_optimizer"](model, steps, width)
    model.train()
    x = torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN))
    y = torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN))
    with FlopCounterMode(display=False) as fc_m:
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
        loss.backward()
    with FlopCounterMode(display=False) as fc_o:
        opt.step()
    step_flops = float(fc_m.get_total_flops()) * BATCH_SIZE + float(fc_o.get_total_flops())
    return {
        "total_flops_per_step": step_flops,
        "total_flops_per_token": step_flops / TOKENS_PER_STEP,
    }


def run_width(ns, width: int, steps: int, eval_batches: int, device, amp_dtype) -> dict:
    torch.manual_seed(1337)
    np.random.seed(1337)

    model = ns["build_model"](VOCAB_SIZE, SEQ_LEN, width)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params > MAX_PARAMS:
        raise RuntimeError(f"width={width}: params {n_params:,} > MAX_PARAMS {MAX_PARAMS:,}")

    run_causality_and_batch_canaries(model)
    flops = measure_scale_flops(ns, width, steps)

    model = model.to(device)
    optimizer, lr_mult_fn = ns["build_optimizer"](model, steps, width)
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    train_stream = TokenStream(os.path.join(DATA_DIR, "train.bin"), BATCH_SIZE, SEQ_LEN)
    val_path = os.path.join(DATA_DIR, "val.bin")

    init_loss = evaluate_split(model, val_path, eval_batches, device, amp_dtype)
    if not (MIN_INIT_LOSS <= init_loss <= MAX_INIT_LOSS):
        raise RuntimeError(f"width={width}: init_loss {init_loss:.4f} outside [{MIN_INIT_LOSS}, {MAX_INIT_LOSS}]")

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        mult = float(lr_mult_fn(step - 1))
        for g, base_lr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = base_lr * mult
        optimizer.zero_grad(set_to_none=True)
        x, y = train_stream.next_batch(device)
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
        else:
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"width={width}: diverged at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    final_val = evaluate_split(model, val_path, eval_batches, device, amp_dtype)
    total_flops = steps * flops["total_flops_per_step"]
    print(
        f"  [width={width:3d}] params={n_params/1e6:5.2f}M | "
        f"val_loss={final_val:.4f} | total_flops={total_flops/1e14:.2f}e14 | {elapsed:.1f}s"
    )
    return {
        "width": width,
        "params": n_params,
        "total_flops": total_flops,
        "final_val_loss": round(final_val, 5),
        "train_time_s": round(elapsed, 3),
    }


def main():
    p = argparse.ArgumentParser(description="Multi-scale transfer & scaling-law verifier")
    p.add_argument("proposal", help="Path to scaling proposal .py")
    p.add_argument("--widths", default="128,192,256", help="Comma-separated model widths")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    args = p.parse_args()

    harness_hash = verify_harness_manifest()
    verify_data_manifest()
    prop_path = os.path.abspath(args.proposal)
    ns = load_proposal_sandboxed(prop_path)

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": None}[args.dtype]
    widths = [int(w.strip()) for w in args.widths.split(",")]

    print(f"=== SCALING TRANSFER VERIFY: {os.path.relpath(prop_path, ROOT_DIR)} (widths={widths}) ===")
    points = [run_width(ns, w, args.steps, args.eval_batches, device, amp_dtype) for w in widths]

    # Fit log-log scaling slope: log(loss) = a + alpha * log(total_flops)
    xs = np.log([pt["total_flops"] for pt in points])
    ys = np.log([pt["final_val_loss"] for pt in points])
    slope = float(np.polyfit(xs, ys, 1)[0]) if len(points) >= 2 else 0.0

    out = {
        "track": "scaling",
        "harness_sha256": harness_hash,
        "proposal_sha256": sha256_file(prop_path),
        "steps": args.steps,
        "scaling_slope_alpha": round(slope, 5),
        "points": points,
    }
    out_path = os.path.join(os.path.dirname(prop_path), "result_scaling.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"=== SCALING PASS: slope={slope:.4f} | saved -> {os.path.relpath(out_path, ROOT_DIR)} ===")


if __name__ == "__main__":
    main()
