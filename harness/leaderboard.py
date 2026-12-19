"""
Leaderboard & Registry Generator.

Scans experiments/*/result_<tier>.json, verifies that:
  1. harness_sha256 matches the current sealed harness/MANIFEST.sha256
  2. proposal_sha256 matches the actual experiments/<id>/proposal.py on disk
Computes exact interpolated compute multipliers relative to 0000_baseline_gpt2:
  - M_flops: FLOPs_baseline(L*) / FLOPs_candidate(L*)  [primary metric!]
  - M_tokens: Tokens_baseline(L*) / Tokens_candidate(L*)
  - M_time: WallTime_baseline(L*) / WallTime_candidate(L*)
Writes:
  - leaderboard/LEADERBOARD.md
  - leaderboard/registry.jsonl
"""

import argparse
import glob
import json
import math
import os
from datetime import datetime, timezone

from harness.verify import sha256_file, verify_harness_manifest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")
LEADERBOARD_DIR = os.path.join(ROOT_DIR, "leaderboard")


def interp_metric_at_loss(history: list[dict], target_loss: float, key: str) -> float | None:
    """Log-linear interpolation of compute metric at first crossing of val_loss <= target_loss."""
    for i in range(1, len(history)):
        prev = history[i - 1]
        curr = history[i]
        l0, l1 = prev["val_loss"], curr["val_loss"]
        if l1 <= target_loss < l0:
            frac = (l0 - target_loss) / (l0 - l1)
            x0, x1 = prev[key], curr[key]
            if x0 > 0 and x1 > 0:
                return math.exp(math.log(x0) + frac * (math.log(x1) - math.log(x0)))
            return x0 + frac * (x1 - x0)
        if l1 <= target_loss and l0 <= target_loss:
            return curr[key]
    return None


def mean_history(runs: list[dict]) -> list[dict]:
    """Average validation curves across seeds at aligned step indices."""
    n_pts = len(runs[0]["history"])
    out = []
    for i in range(n_pts):
        pts = [r["history"][i] for r in runs]
        out.append({
            "step": pts[0]["step"],
            "tokens": pts[0]["tokens"],
            "total_flops": sum(p["total_flops"] for p in pts) / len(pts),
            "train_time_s": sum(p["train_time_s"] for p in pts) / len(pts),
            "val_loss": sum(p["val_loss"] for p in pts) / len(pts),
        })
    return out


def build_leaderboard(tier: str = "fast", baseline_id: str = "0000_baseline_gpt2") -> None:
    harness_hash = verify_harness_manifest()
    pattern = os.path.join(EXPERIMENTS_DIR, "*", f"result_{tier}.json")
    files = sorted(glob.glob(pattern))

    verified: dict[str, dict] = {}
    rejected: list[tuple[str, str]] = []

    for fpath in files:
        exp_dir = os.path.dirname(fpath)
        exp_id = os.path.basename(exp_dir)
        prop_path = os.path.join(exp_dir, "proposal.py")
        if not os.path.exists(prop_path):
            rejected.append((exp_id, "missing proposal.py"))
            continue

        with open(fpath) as f:
            data = json.load(f)

        if data.get("harness_sha256") != harness_hash:
            rejected.append((exp_id, "stale/mismatched harness_sha256"))
            continue
        if data.get("proposal_sha256") != sha256_file(prop_path):
            rejected.append((exp_id, "proposal.py modified after verification"))
            continue

        verified[exp_id] = data

    if baseline_id not in verified:
        print(f"Baseline `{baseline_id}` has no verified result for tier `{tier}` yet.")
        return

    base = verified[baseline_id]
    base_hist = mean_history(base["runs"])
    target_loss = base["mean_val_loss"]
    base_last = base_hist[-1]

    rows = []
    for exp_id, data in verified.items():
        hist = mean_history(data["runs"])
        if exp_id == baseline_id:
            m_flops = m_tokens = m_time = 1.0
        else:
            f_hit = interp_metric_at_loss(hist, target_loss, "total_flops")
            t_hit = interp_metric_at_loss(hist, target_loss, "tokens")
            w_hit = interp_metric_at_loss(hist, target_loss, "train_time_s")
            m_flops = base_last["total_flops"] / f_hit if f_hit else 0.0
            m_tokens = base_last["tokens"] / t_hit if t_hit else 0.0
            m_time = base_last["train_time_s"] / w_hit if w_hit else 0.0

        rows.append({
            "experiment_id": exp_id,
            "tier": tier,
            "val_loss": data["mean_val_loss"],
            "val_bpb": data["mean_val_bpb"],
            "test_loss": data.get("mean_test_loss"),
            "delta_loss": round(data["mean_val_loss"] - target_loss, 5),
            "m_flops": round(m_flops, 3),
            "m_tokens": round(m_tokens, 3),
            "m_time": round(m_time, 3),
            "params_m": round(data["params"] / 1e6, 2),
            "flops_per_tok_m": round(data["flops"]["total_flops_per_token"] / 1e6, 2),
            "train_time_s": data["mean_train_time_s"],
            "proposal_sha256": data["proposal_sha256"][:12],
        })

    # Determine strict Champion (must beat best M_flops WITHOUT regressing held-out test loss)
    rows.sort(key=lambda r: (-r["m_flops"], r["val_loss"]))
    base_row = next(r for r in rows if r["experiment_id"] == baseline_id)
    best_test = min(
        (r["test_loss"] for r in rows if r["test_loss"] is not None),
        default=None,
    )

    os.makedirs(LEADERBOARD_DIR, exist_ok=True)

    # Write machine-readable JSONL for swarm agents
    reg_path = os.path.join(LEADERBOARD_DIR, "registry.jsonl")
    with open(reg_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Write human-readable Markdown leaderboard
    md_lines = [
        "# Open Compute Multipliers Leaderboard",
        "",
        f"> **Tier:** `{tier}` | **Baseline:** `{baseline_id}` (`val_loss = {target_loss:.4f}`, `val_bpb = {base['mean_val_bpb']:.4f}`)  ",
        f"> **Harness SHA-256:** `{harness_hash[:16]}` | **Updated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "**Primary Metric — `M(FLOPs)`:** Ratio of `FlopCounterMode` training FLOPs required by the baseline vs. the candidate to reach the baseline's final validation loss (`L*`).  ",
        "**Trust Model:** Local `result_fast.json` files are cryptographically hash-bound to `proposal.py` and `harness/MANIFEST.sha256`, but **official promotion requires independent reproduction** on a maintainer/CI runner plus beating held-out `test.bin` loss.",
        "",
        "| Rank | Experiment | M(FLOPs) | M(Tokens) | M(Time) | Val Loss | Test Loss | Val BPB | FLOPs/tok | Time | SHA |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for idx, r in enumerate(rows, 1):
        fmt_m = lambda v: f"**{v:.2f}x**" if v >= 1.0 else "<1.00x"
        t_str = f"{r['test_loss']:.4f}" if r["test_loss"] is not None else "—"
        if r["test_loss"] is not None and best_test is not None and r["test_loss"] == best_test:
            t_str = f"**{t_str}**"
        md_lines.append(
            f"| {idx} | `{r['experiment_id']}` | {fmt_m(r['m_flops'])} | {fmt_m(r['m_tokens'])} | "
            f"{fmt_m(r['m_time'])} | {r['val_loss']:.4f} | {t_str} | {r['val_bpb']:.4f} | "
            f"{r['flops_per_tok_m']:.1f}M | {r['train_time_s']:.1f}s | `{r['proposal_sha256']}` |"
        )

    if rejected:
        md_lines += ["", "## Rejected / Unverified Entries", ""]
        for exp_id, reason in rejected:
            md_lines.append(f"- `{exp_id}`: {reason}")

    md_path = os.path.join(LEADERBOARD_DIR, "LEADERBOARD.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n".join(md_lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tier", default="fast")
    p.add_argument("--baseline", default="0000_baseline_gpt2")
    args = p.parse_args()
    build_leaderboard(tier=args.tier, baseline_id=args.baseline)


if __name__ == "__main__":
    main()
