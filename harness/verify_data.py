"""
Track 4 — Training Data Filtering & Curriculum Verifier (Anti-Reward-Hack).

Directly covers Pillar 5 (Training Data & Curricula):
  - Proposal receives ONLY a pool of tokenized training chunks from `train.bin` —
    NEVER `val.bin` or `test.bin`.
  - Proposal returns a selected/ordered list of chunk indices (e.g. deduplication,
    entropy/perplexity filtering, difficulty curriculum, diversity sampling).
  - Harness trains the FIXED reference baseline model (`0000_baseline_gpt2`) on the
    selected stream for a fixed token budget and evaluates on immutable `val.bin` / `test.bin`.
  - Anti-cheat: blocks index repetition abuse (max 2x per chunk) and validates all indices
    lie strictly inside the provided training pool.

Contract for data curriculum proposals (`proposal_data.py`):
  - select_curriculum(chunk_stats: list[dict], target_chunks: int) -> list[int]
    where each entry in `chunk_stats` has:
      {"idx": int, "unique_ratio": float, "entropy": float, "mean_id": float, "std_id": float}
"""

import argparse
import collections
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from harness.spec import BATCH_SIZE, GRAD_CLIP_NORM, SEQ_LEN, VOCAB_SIZE
from harness.verify import (
    DATA_DIR,
    ROOT_DIR,
    evaluate_split,
    load_proposal_sandboxed,
    sha256_file,
    verify_data_manifest,
    verify_harness_manifest,
)


def build_chunk_pool(train_path: str, n_pool_chunks: int) -> tuple[np.ndarray, list[dict]]:
    data = np.memmap(train_path, dtype=np.uint16, mode="r")
    stride = SEQ_LEN + 1
    max_chunks = (len(data) - 1) // stride
    n_pool = min(n_pool_chunks, max_chunks)
    chunks = np.array(data[: n_pool * stride], dtype=np.uint16).reshape(n_pool, stride)

    stats = []
    for idx in range(n_pool):
        row = chunks[idx, :-1]
        vals, counts = np.unique(row, return_counts=True)
        probs = counts / float(SEQ_LEN)
        ent = float(-np.sum(probs * np.log2(probs + 1e-12)))
        stats.append({
            "idx": idx,
            "unique_ratio": round(len(vals) / float(SEQ_LEN), 5),
            "entropy": round(ent, 5),
            "mean_id": round(float(row.mean()), 2),
            "std_id": round(float(row.std()), 2),
        })
    return chunks, stats


def main():
    p = argparse.ArgumentParser(description="Anti-reward-hack data filtering & curriculum verifier")
    p.add_argument("proposal", help="Path to data curriculum proposal .py")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--pool-mult", type=int, default=3, help="Candidate pool size = pool_mult * needed chunks")
    p.add_argument("--max-repeat", type=int, default=2, help="Max times any single chunk may be selected")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    args = p.parse_args()

    harness_hash = verify_harness_manifest()
    verify_data_manifest()
    prop_path = os.path.abspath(args.proposal)
    ns = load_proposal_sandboxed(prop_path, required_funcs=("select_curriculum",))
    if "select_curriculum" not in ns:
        raise RuntimeError("Data proposal must define `select_curriculum(chunk_stats, target_chunks)`.")

    target_chunks = args.steps * BATCH_SIZE
    chunks, stats = build_chunk_pool(os.path.join(DATA_DIR, "train.bin"), target_chunks * args.pool_mult)

    selected = ns["select_curriculum"](stats, target_chunks)
    if not isinstance(selected, list) or len(selected) != target_chunks:
        raise RuntimeError(f"Expected list of {target_chunks} indices, got {type(selected)} len={len(selected) if isinstance(selected, list) else 'N/A'}")
    if any((not isinstance(i, int)) or i < 0 or i >= len(chunks) for i in selected):
        raise RuntimeError("Selected chunk index out of bounds!")
    counts = collections.Counter(selected)
    if max(counts.values()) > args.max_repeat:
        raise RuntimeError(f"Anti-duplication limit exceeded: chunk repeated {max(counts.values())}x (max {args.max_repeat}x)")

    # Train fixed reference baseline model from experiments/0000_baseline_gpt2/proposal.py
    base_ns = load_proposal_sandboxed(os.path.join(ROOT_DIR, "experiments", "0000_baseline_gpt2", "proposal.py"))
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": None}[args.dtype]

    torch.manual_seed(1337)
    model = base_ns["build_model"](VOCAB_SIZE, SEQ_LEN).to(device)
    optimizer, lr_mult_fn = base_ns["build_optimizer"](model, args.steps)
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        mult = float(lr_mult_fn(step - 1))
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * mult
        batch_ids = selected[(step - 1) * BATCH_SIZE : step * BATCH_SIZE]
        batch = torch.from_numpy(chunks[batch_ids].astype(np.int64)).to(device)
        x, y = batch[:, :-1], batch[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                loss = F.cross_entropy(model(x).view(-1, VOCAB_SIZE), y.view(-1))
        else:
            loss = F.cross_entropy(model(x).view(-1, VOCAB_SIZE), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

    elapsed = time.perf_counter() - t0
    val_loss = evaluate_split(model, os.path.join(DATA_DIR, "val.bin"), 20, device, amp_dtype)
    res = {
        "track": "data_curriculum",
        "harness_sha256": harness_hash,
        "proposal_sha256": sha256_file(prop_path),
        "steps": args.steps,
        "val_loss": round(val_loss, 5),
        "train_time_s": round(elapsed, 3),
    }
    out_path = os.path.join(os.path.dirname(prop_path), "result_data.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== DATA CURRICULUM PASS: val_loss={val_loss:.4f} | {elapsed:.1f}s | saved -> {os.path.relpath(out_path, ROOT_DIR)} ===")


if __name__ == "__main__":
    main()
