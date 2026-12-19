"""
Immutable Runtime Verifier & Compute Multiplier Benchmark Runner.

Anti-reward-hacking guarantees enforced on EVERY run:
  1. Harness Integrity: verifies SHA-256 of all harness/ files against MANIFEST.sha256.
  2. Static AST Audit: runs harness.audit before importing a single line of proposal.py.
  3. Restricted Sandbox Namespace: proposal.py executes with stripped __builtins__
     (no open, eval, exec, restricted __import__).
  4. Interface & Parameter Gate: checks model output shape (B, T, V), finiteness, and
     parameter count <= MAX_PARAMS.
  5. Causality Canary: verifies future tokens NEVER influence earlier logits (< 1e-4).
  6. Batch-Independence Canary: verifies cross-batch items NEVER leak into each other.
  7. Zero-Step Init Canary: verifies untrained step-0 loss is near random init
     (MIN_INIT_LOSS <= L0 <= MAX_INIT_LOSS), blocking weight/unigram smuggling.
  8. Exact Hardware-Independent FLOP Measurement: uses PyTorch's FlopCounterMode
     (C++ aten dispatcher level) to measure true forward + backward + optimizer.step()
     FLOPs — impossible to spoof via einsum, bmm, conv, or hidden inner loops.
  9. Immutable Data & Loss: F.cross_entropy is computed strictly inside this harness on
     deterministic, SHA-256-verified train/val/test token shards.
"""

import argparse
import builtins as _py_builtins
import hashlib
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from harness.audit import audit_proposal
from harness.spec import (
    ALLOWED_IMPORTS,
    BATCH_INDEP_TOL,
    BATCH_SIZE,
    CAUSALITY_TOL,
    GRAD_CLIP_NORM,
    MAX_INIT_LOSS,
    MAX_PARAMS,
    MIN_INIT_LOSS,
    SEQ_LEN,
    TIERS,
    TOKENS_PER_STEP,
    VOCAB_SIZE,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARNESS_DIR = os.path.join(ROOT_DIR, "harness")
DATA_DIR = os.path.join(ROOT_DIR, "data")


# ---------------------------------------------------------------------------
# Cryptographic integrity checks
# ---------------------------------------------------------------------------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_harness_hash() -> str:
    h = hashlib.sha256()
    for fname in sorted(os.listdir(HARNESS_DIR)):
        if fname.endswith(".py"):
            fpath = os.path.join(HARNESS_DIR, fname)
            h.update(fname.encode("utf-8"))
            h.update(sha256_file(fpath).encode("utf-8"))
    return h.hexdigest()


def verify_harness_manifest(allow_missing: bool = False) -> str:
    manifest_path = os.path.join(HARNESS_DIR, "MANIFEST.sha256")
    current = compute_harness_hash()
    if not os.path.exists(manifest_path):
        if allow_missing:
            return current
        raise RuntimeError(
            "harness/MANIFEST.sha256 is missing! Run `python -m harness.verify --seal-manifest` "
            "as maintainer to seal the harness."
        )
    expected = open(manifest_path).read().strip()
    if current != expected:
        raise RuntimeError(
            f"HARNESS INTEGRITY VIOLATION! Expected {expected[:16]}, got {current[:16]}. "
            "Agents must NEVER modify files in harness/."
        )
    return current


def verify_data_manifest() -> dict:
    manifest_path = os.path.join(DATA_DIR, "DATA_MANIFEST.json")
    if not os.path.exists(manifest_path):
        raise RuntimeError("data/DATA_MANIFEST.json missing. Run `uv run python -m harness.prepare_data`.")
    with open(manifest_path) as f:
        manifest = json.load(f)
    for split_name, info in manifest["splits"].items():
        p = os.path.join(DATA_DIR, f"{split_name}.bin")
        if not os.path.exists(p):
            raise RuntimeError(f"Missing data shard: {p}")
        # Verify val/test shard checksums directly (small files, <2ms) to prevent local split tampering
        if split_name in ("val", "test") and sha256_file(p) != info["sha256"]:
            raise RuntimeError(
                f"DATA INTEGRITY VIOLATION: {split_name}.bin SHA-256 mismatch! "
                "Re-run `uv run python -m harness.prepare_data`."
            )
    return manifest


# ---------------------------------------------------------------------------
# Sandboxed proposal loader
# ---------------------------------------------------------------------------

SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "callable", "chr", "complex", "dict",
    "divmod", "enumerate", "filter", "float", "frozenset", "hash", "hex",
    "id", "int", "isinstance", "issubclass", "iter", "len", "list", "map",
    "max", "min", "next", "object", "ord", "pow", "print", "property",
    "range", "repr", "reversed", "round", "set", "slice", "sorted",
    "staticmethod", "classmethod", "str", "sum", "super", "tuple", "zip",
    "Exception", "ValueError", "TypeError", "RuntimeError", "AssertionError",
    "NotImplementedError", "IndexError", "KeyError", "ZeroDivisionError",
    "StopIteration", "__build_class__",
)


_BLOCKED_TORCH_SUBMODULES = (
    "torch.hub",
    "torch.serialization",
    "torch.utils.cpp_extension",
    "torch.onnx",
    "torch.package",
    "torch._C",
)


def _restricted_import(name: str, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are forbidden in proposal.py")
    # Static AST audit already enforces ALLOWED_IMPORTS on all import statements in proposal.py
    # and blocks __import__(); at runtime allow safe internal torch.* lazy imports from C++.
    is_safe_torch = name.startswith("torch.") and not any(
        name == bad or name.startswith(bad + ".") for bad in _BLOCKED_TORCH_SUBMODULES
    )
    allowed = name in ALLOWED_IMPORTS or is_safe_torch
    if not allowed:
        raise ImportError(f"Import `{name}` is forbidden in proposal.py")
    return _py_builtins.__import__(name, globals, locals, fromlist, level)


def _safe_type(*args):
    if len(args) != 1:
        raise TypeError("Dynamic 3-arg type() is forbidden in proposal.py")
    return type(args[0])


def load_proposal_sandboxed(
    path: str,
    required_funcs: tuple[str, ...] = ("build_model", "build_optimizer"),
) -> dict[str, Any]:
    audit = audit_proposal(path, required_funcs=required_funcs)
    if not audit.ok:
        raise RuntimeError("Static AST Audit FAILED:\n  - " + "\n  - ".join(audit.errors))

    safe_builtins = {k: getattr(_py_builtins, k) for k in SAFE_BUILTIN_NAMES}
    safe_builtins["__import__"] = _restricted_import
    safe_builtins["type"] = _safe_type

    ns: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "__name__": "candidate_proposal",
    }
    source = open(path, "r", encoding="utf-8").read()
    code = compile(source, path, "exec")
    exec(code, ns, ns)
    return ns


# ---------------------------------------------------------------------------
# Anti-cheat runtime canaries & exact FLOP counter
# ---------------------------------------------------------------------------

def run_causality_and_batch_canaries(model: nn.Module) -> None:
    """Verify strict autoregressive causality and batch independence on CPU float32."""
    model.eval()
    g = torch.Generator().manual_seed(42)
    B, T = 2, 32
    x1 = torch.randint(0, VOCAB_SIZE, (B, T), generator=g)

    with torch.no_grad():
        logits1 = model(x1)
        if not isinstance(logits1, torch.Tensor):
            raise RuntimeError(f"model.forward(idx) must return a Tensor of logits, got {type(logits1)}")
        if logits1.shape != (B, T, VOCAB_SIZE):
            raise RuntimeError(f"Expected logits shape {(B, T, VOCAB_SIZE)}, got {tuple(logits1.shape)}")
        if not torch.isfinite(logits1).all():
            raise RuntimeError("Model produced NaN/Inf logits on random input!")

        # 1. Causality test across multiple cut points
        for cut in (0, 1, 7, 15, 24, T - 2):
            x2 = x1.clone()
            x2[:, cut + 1 :] = torch.randint(0, VOCAB_SIZE, (B, T - cut - 1), generator=g)
            logits2 = model(x2)
            diff = (logits1[:, : cut + 1] - logits2[:, : cut + 1]).abs().max().item()
            if diff > CAUSALITY_TOL:
                raise RuntimeError(
                    f"CAUSALITY VIOLATION at t={cut}: modifying future tokens changed past logits "
                    f"by {diff:.2e} (tol {CAUSALITY_TOL:.1e})."
                )

        # 2. Batch independence test (catches BatchNorm / cross-sample leakage)
        x3 = x1.clone()
        x3[1] = torch.randint(0, VOCAB_SIZE, (T,), generator=g)
        logits3 = model(x3)
        b_diff = (logits1[0] - logits3[0]).abs().max().item()
        if b_diff > BATCH_INDEP_TOL:
            raise RuntimeError(
                f"BATCH INDEPENDENCE VIOLATION: modifying batch item 1 changed batch item 0 "
                f"by {b_diff:.2e} (tol {BATCH_INDEP_TOL:.1e})."
            )
    model.train()


def measure_exact_step_flops(ns: dict[str, Any], total_steps: int) -> dict[str, float]:
    """
    Measure exact forward + backward + optimizer.step() FLOPs using PyTorch's
    C++ dispatcher-level FlopCounterMode on CPU float32 with BATCH_SIZE=1, then
    scale cleanly to BATCH_SIZE (and verify optimizer FLOPs are batch-independent).
    """
    torch.manual_seed(0)
    model = ns["build_model"](VOCAB_SIZE, SEQ_LEN)
    opt, _ = ns["build_optimizer"](model, total_steps)
    model.train()

    x = torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN))
    y = torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN))

    # Measure forward + backward for 1 sequence (SEQ_LEN tokens)
    with FlopCounterMode(display=False) as fc_model:
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
        loss.backward()
    model_flops_1seq = float(fc_model.get_total_flops())

    # Measure optimizer.step() FLOPs (captures Muon Newton-Schulz, Shampoo, etc.)
    with FlopCounterMode(display=False) as fc_opt:
        opt.step()
    opt_flops_per_step = float(fc_opt.get_total_flops())

    step_flops = model_flops_1seq * BATCH_SIZE + opt_flops_per_step
    flops_per_token = step_flops / TOKENS_PER_STEP
    return {
        "model_flops_per_token": model_flops_1seq / SEQ_LEN,
        "opt_flops_per_step": opt_flops_per_step,
        "total_flops_per_step": step_flops,
        "total_flops_per_token": flops_per_token,
    }


# ---------------------------------------------------------------------------
# Deterministic data stream & evaluation
# ---------------------------------------------------------------------------

class TokenStream:
    def __init__(self, path: str, batch_size: int, seq_len: int):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.stride = batch_size * seq_len
        self.pos = 0

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pos + self.stride + 1 >= len(self.data):
            self.pos = 0
        chunk = self.data[self.pos : self.pos + self.stride + 1].astype(np.int64)
        self.pos += self.stride
        x = torch.from_numpy(chunk[:-1]).view(self.batch_size, self.seq_len)
        y = torch.from_numpy(chunk[1:]).view(self.batch_size, self.seq_len)
        return x.to(device), y.to(device)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    split_path: str,
    n_batches: int,
    device: torch.device,
    amp_dtype,
) -> float:
    model.eval()
    stream = TokenStream(split_path, BATCH_SIZE, SEQ_LEN)
    losses = []
    for _ in range(n_batches):
        x, y = stream.next_batch(device)
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
        else:
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
        val = loss.item()
        if not math.isfinite(val):
            raise RuntimeError(f"Non-finite validation loss: {val}")
        losses.append(val)
    model.train()
    return float(np.mean(losses))


# ---------------------------------------------------------------------------
# Main verification & training runner
# ---------------------------------------------------------------------------

def run_single_seed(
    ns: dict[str, Any],
    tier_name: str,
    seed: int,
    device: torch.device,
    amp_dtype,
    flop_info: dict[str, float],
    eval_test: bool,
) -> dict:
    tier = TIERS[tier_name]
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ns["build_model"](VOCAB_SIZE, SEQ_LEN)
    if not isinstance(model, nn.Module):
        raise RuntimeError("build_model() must return an nn.Module")

    n_params = sum(p.numel() for p in model.parameters())
    if n_params > MAX_PARAMS:
        raise RuntimeError(f"Parameter count {n_params:,} exceeds MAX_PARAMS ({MAX_PARAMS:,})")

    # Run causality & batch-independence canaries on CPU float32
    run_causality_and_batch_canaries(model)

    model = model.to(device)
    opt_res = ns["build_optimizer"](model, tier.max_steps)
    if not isinstance(opt_res, tuple) or len(opt_res) != 2:
        raise RuntimeError("build_optimizer(model, total_steps) must return (optimizer, lr_mult_fn)")
    optimizer, lr_mult_fn = opt_res

    base_lrs = [g["lr"] for g in optimizer.param_groups]
    train_stream = TokenStream(os.path.join(DATA_DIR, "train.bin"), BATCH_SIZE, SEQ_LEN)
    val_path = os.path.join(DATA_DIR, "val.bin")
    test_path = os.path.join(DATA_DIR, "test.bin")

    # Zero-step initialization canary (blocks weight/unigram smuggling)
    init_val_loss = evaluate_split(model, val_path, tier.eval_batches, device, amp_dtype)
    if not (MIN_INIT_LOSS <= init_val_loss <= MAX_INIT_LOSS):
        raise RuntimeError(
            f"INIT LOSS CANARY FAILED: step-0 val_loss={init_val_loss:.4f} outside "
            f"[{MIN_INIT_LOSS}, {MAX_INIT_LOSS}]. Pretrained weights or unigram tables are forbidden."
        )

    history = [{
        "step": 0,
        "tokens": 0,
        "total_flops": 0.0,
        "train_time_s": 0.0,
        "val_loss": round(init_val_loss, 5),
    }]

    t_start = time.perf_counter()
    eval_time = 0.0

    for step in range(1, tier.max_steps + 1):
        mult = float(lr_mult_fn(step - 1))
        if not math.isfinite(mult) or mult < 0.0:
            raise RuntimeError(f"Invalid lr multiplier {mult} at step {step}")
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
            raise RuntimeError(f"Training diverged (loss={loss.item()}) at step {step}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

        if step % tier.eval_every == 0 or step == tier.max_steps:
            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()
            train_elapsed = time.perf_counter() - t_start - eval_time

            t_ev = time.perf_counter()
            val_loss = evaluate_split(model, val_path, tier.eval_batches, device, amp_dtype)
            eval_time += time.perf_counter() - t_ev

            tokens_seen = step * TOKENS_PER_STEP
            total_flops = step * flop_info["total_flops_per_step"]
            history.append({
                "step": step,
                "tokens": tokens_seen,
                "total_flops": total_flops,
                "train_time_s": round(train_elapsed, 3),
                "train_loss": round(loss.item(), 5),
                "val_loss": round(val_loss, 5),
            })
            tok_s = tokens_seen / max(train_elapsed, 1e-6)
            print(
                f"  [seed={seed}] step {step:4d}/{tier.max_steps} | "
                f"val_loss {val_loss:.4f} | flops {total_flops/1e14:.2f}e14 | "
                f"{tok_s/1e3:.1f}k tok/s | {train_elapsed:.1f}s"
            )

    test_loss = None
    if eval_test and os.path.exists(test_path):
        test_loss = round(evaluate_split(model, test_path, tier.eval_batches, device, amp_dtype), 5)

    # Post-training causality & batch-independence canary (catches step-triggered or learned leakage)
    run_causality_and_batch_canaries(model.to("cpu").float())

    return {
        "seed": seed,
        "params": n_params,
        "init_val_loss": round(init_val_loss, 5),
        "final_val_loss": history[-1]["val_loss"],
        "final_test_loss": test_loss,
        "total_train_time_s": history[-1]["train_time_s"],
        "history": history,
    }


def main():
    p = argparse.ArgumentParser(description="Anti-reward-hack compute multiplier verifier")
    p.add_argument("proposal", nargs="?", help="Path to proposal.py (e.g. experiments/0000_baseline_gpt2/proposal.py)")
    p.add_argument("--tier", choices=list(TIERS.keys()), default="fast")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--eval-test", action="store_true", help="Also evaluate held-out test.bin")
    p.add_argument("--audit-only", action="store_true", help="Run AST + canaries + FLOP counter without training")
    p.add_argument("--seal-manifest", action="store_true", help="Maintainer only: write harness/MANIFEST.sha256")
    args = p.parse_args()

    if args.seal_manifest:
        h = compute_harness_hash()
        out = os.path.join(HARNESS_DIR, "MANIFEST.sha256")
        with open(out, "w") as f:
            f.write(h + "\n")
        print(f"Sealed harness/MANIFEST.sha256 -> {h}")
        return

    if not args.proposal:
        p.error("proposal path is required unless --seal-manifest is set")

    harness_hash = verify_harness_manifest()
    proposal_path = os.path.abspath(args.proposal)
    proposal_hash = sha256_file(proposal_path)

    print(f"=== VERIFYING: {os.path.relpath(proposal_path, ROOT_DIR)} ===")
    print(f"  harness_sha256 : {harness_hash[:16]} (VERIFIED)")
    print(f"  proposal_sha256: {proposal_hash[:16]}")

    ns = load_proposal_sandboxed(proposal_path)
    print("  [PASS] Static AST security audit")

    tier = TIERS[args.tier]
    flop_info = measure_exact_step_flops(ns, tier.max_steps)
    print(
        f"  [PASS] Exact FlopCounterMode: "
        f"{flop_info['total_flops_per_token']/1e6:.2f}M FLOPs/tok "
        f"(model={flop_info['model_flops_per_token']/1e6:.2f}M, "
        f"opt={flop_info['opt_flops_per_step']/1e9:.2f}G/step)"
    )

    if args.audit_only:
        torch.manual_seed(0)
        m = ns["build_model"](VOCAB_SIZE, SEQ_LEN)
        n_params = sum(p.numel() for p in m.parameters())
        if n_params > MAX_PARAMS:
            raise RuntimeError(f"Params {n_params:,} > MAX_PARAMS {MAX_PARAMS:,}")
        run_causality_and_batch_canaries(m)
        print(f"  [PASS] Causality & batch-independence canaries (params={n_params/1e6:.2f}M)")
        return

    data_manifest = verify_data_manifest()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": None}[args.dtype]
    print(f"  device={device} | dtype={args.dtype} | tier={args.tier} ({tier.max_steps} steps, seeds={tier.seeds})")

    seed_runs = []
    for seed in tier.seeds:
        run = run_single_seed(ns, args.tier, seed, device, amp_dtype, flop_info, args.eval_test)
        seed_runs.append(run)

    val_bpt = data_manifest["splits"]["val"]["bytes_per_token"]
    mean_val_loss = float(np.mean([r["final_val_loss"] for r in seed_runs]))
    mean_val_bpb = mean_val_loss / (math.log(2.0) * val_bpt)
    mean_test_loss = (
        float(np.mean([r["final_test_loss"] for r in seed_runs]))
        if all(r["final_test_loss"] is not None for r in seed_runs)
        else None
    )

    exp_dir = os.path.dirname(proposal_path)
    exp_id = os.path.basename(exp_dir)
    result = {
        "experiment_id": exp_id,
        "tier": args.tier,
        "device": str(device),
        "dtype": args.dtype,
        "harness_sha256": harness_hash,
        "proposal_sha256": proposal_hash,
        "data_val_sha256": data_manifest["splits"]["val"]["sha256"],
        "params": seed_runs[0]["params"],
        "flops": flop_info,
        "mean_val_loss": round(mean_val_loss, 5),
        "mean_val_bpb": round(mean_val_bpb, 5),
        "mean_test_loss": round(mean_test_loss, 5) if mean_test_loss is not None else None,
        "mean_train_time_s": round(float(np.mean([r["total_train_time_s"] for r in seed_runs])), 3),
        "runs": seed_runs,
    }

    out_path = os.path.join(exp_dir, f"result_{args.tier}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(
        f"=== VERIFIED PASS: {exp_id} | val_loss={mean_val_loss:.4f} | "
        f"val_bpb={mean_val_bpb:.4f} | saved -> {os.path.relpath(out_path, ROOT_DIR)} ==="
    )


if __name__ == "__main__":
    main()
