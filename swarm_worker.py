"""
Plug-and-Play Autonomous Swarm Worker for Open Compute Multipliers.

Works with ANY OpenAI-compatible endpoint:
  - Local open-weights models via Ollama (`http://localhost:11434/v1`)
  - Local/cluster vLLM / SGLang / LM Studio (`http://localhost:8000/v1`)
  - OpenRouter / Together / Fireworks / Gemini OpenAI-compat / OpenAI

Usage:
  export SWARM_API_BASE="http://localhost:11434/v1"   # or your API endpoint
  export SWARM_API_KEY="ollama"                       # or your API key
  export SWARM_MODEL="qwen2.5-coder:32b"              # any model you want
  uv run python swarm_worker.py --agent-id my_rig --iterations 5 --tier fast
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
REGISTRY_PATH = os.path.join(ROOT_DIR, "leaderboard", "registry.jsonl")
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")


def read_frontier() -> list[dict]:
    if not os.path.exists(REGISTRY_PATH):
        return []
    rows = []
    with open(REGISTRY_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rows.sort(key=lambda r: (-r.get("m_flops", 0.0), r.get("val_loss", 99.0)))
    return rows


def call_llm(api_base: str, api_key: str, model: str, system_prompt: str, user_prompt: str) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.7,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM API HTTP {exc.code}: {body[:500]}") from exc


def extract_tagged_blocks(text: str) -> tuple[str, str, str]:
    slug_m = re.search(r"SLUG:\s*([a-z0-9_]+)", text)
    slug = slug_m.group(1)[:32] if slug_m else "candidate"

    hyp_m = re.search(r"```markdown\s*(.*?)```", text, re.DOTALL)
    hypothesis = hyp_m.group(1).strip() if hyp_m else "# Hypothesis\nAutonomous swarm proposal."

    py_m = re.search(r"```python\s*(.*?)```", text, re.DOTALL)
    if not py_m:
        raise ValueError("LLM response did not contain a ```python ... ``` code block.")
    code = py_m.group(1).strip() + "\n"
    return slug, hypothesis, code


def run_cmd(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=ROOT_DIR, capture_output=True, text=True)
    return proc.returncode, (proc.stdout + "\n" + proc.stderr).strip()


def build_prompt(frontier: list[dict], champion_id: str, champion_code: str, recent_notes: list[str]) -> tuple[str, str]:
    agents_md = open(os.path.join(ROOT_DIR, "AGENTS.md")).read()
    system = (
        "You are an autonomous LLM pretraining researcher in the Open Compute Multipliers swarm. "
        "Your goal is to invent a genuine, non-hacky algorithmic compute multiplier (architecture, "
        "optimizer, initialization, normalization, or LR/WD schedule) that beats the current champion's "
        "M(FLOPs) under PyTorch FlopCounterMode.\n\n"
        "STRICT RULES:\n"
        "- Follow AGENTS.md to the letter.\n"
        "- Only allowed imports: math, typing, dataclasses, functools, itertools, collections, "
        "torch, torch.nn, torch.nn.functional, torch.optim, torch.utils.checkpoint.\n"
        "- Must pass causality canary, batch-independence canary, zero-step init loss in [9.5, 15.0], "
        "<= 35M params, <= 32 KB.\n\n"
        "OUTPUT FORMAT (exact):\n"
        "SLUG: short_snake_case_name\n"
        "```markdown\n# Hypothesis ...\n```\n"
        "```python\n# Complete self-contained proposal.py\n```\n"
    )
    frontier_summary = "\n".join(
        f"- {r['experiment_id']}: M(FLOPs)={r['m_flops']:.2f}x, val_loss={r['val_loss']:.4f}, "
        f"FLOPs/tok={r['flops_per_tok_m']:.1f}M"
        for r in frontier[:10]
    )
    notes_str = "\n".join(recent_notes[-6:]) if recent_notes else "(none yet)"
    user = (
        f"## Current Frontier (leaderboard/registry.jsonl)\n{frontier_summary}\n\n"
        f"## Recent Swarm Attempt Log\n{notes_str}\n\n"
        f"## Current Champion (`{champion_id}/proposal.py`)\n```python\n{champion_code}\n```\n\n"
        f"## AGENTS.md Reference\n{agents_md}\n\n"
        "Propose ONE clean, well-motivated algorithmic improvement on top of the champion. "
        "Output SLUG, ```markdown``` hypothesis, and complete ```python``` proposal.py."
    )
    return system, user


def main():
    p = argparse.ArgumentParser(description="Autonomous Open Compute Multipliers swarm worker")
    p.add_argument("--agent-id", default="swarm_node", help="Short identifier for your worker/rig")
    p.add_argument("--iterations", type=int, default=3, help="Number of research iterations to run")
    p.add_argument("--tier", choices=["fast", "standard", "official"], default="fast")
    p.add_argument("--api-base", default=os.environ.get("SWARM_API_BASE", "http://localhost:11434/v1"))
    p.add_argument("--api-key", default=os.environ.get("SWARM_API_KEY", "ollama"))
    p.add_argument("--model", default=os.environ.get("SWARM_MODEL", "qwen2.5-coder:32b"))
    p.add_argument("--dry-run", action="store_true", help="Print frontier & config without calling LLM")
    args = p.parse_args()

    frontier = read_frontier()
    if not frontier:
        print("No verified frontier found. Run baseline verification first (see README.md).")
        sys.exit(1)

    champion = frontier[0]
    print(
        f"[swarm_worker] agent={args.agent_id} | model={args.model} | endpoint={args.api_base} | "
        f"champion={champion['experiment_id']} (M_flops={champion['m_flops']:.2f}x)"
    )
    if args.dry_run:
        print("[dry-run] Frontier loaded and worker ready.")
        return

    recent_notes: list[str] = []
    for it in range(1, args.iterations + 1):
        frontier = read_frontier()
        champion = frontier[0]
        champ_id = champion["experiment_id"]
        champ_code = open(os.path.join(EXPERIMENTS_DIR, champ_id, "proposal.py")).read()

        print(f"\n=== Iteration {it}/{args.iterations} (forking {champ_id} @ {champion['m_flops']:.2f}x) ===")
        sys_p, usr_p = build_prompt(frontier, champ_id, champ_code, recent_notes)
        reply = call_llm(args.api_base, args.api_key, args.model, sys_p, usr_p)

        try:
            slug, hypothesis, code = extract_tagged_blocks(reply)
        except Exception as exc:
            print(f"  [SKIP] Parse error: {exc}")
            recent_notes.append(f"Iter {it}: parse error ({exc})")
            continue

        date_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_agent = re.sub(r"[^a-z0-9_]", "", args.agent_id.lower()) or "agent"
        exp_id = f"{date_str}_{safe_agent}_{slug}"
        exp_dir = os.path.join(EXPERIMENTS_DIR, exp_id)
        os.makedirs(exp_dir, exist_ok=True)

        prop_path = os.path.join(exp_dir, "proposal.py")
        hyp_path = os.path.join(exp_dir, "hypothesis.md")
        with open(prop_path, "w") as f:
            f.write(code)
        with open(hyp_path, "w") as f:
            f.write(hypothesis + "\n")

        # 1. Fast anti-cheat audit + canaries (~2s)
        rc, out = run_cmd(["uv", "run", "python", "-m", "harness.verify", prop_path, "--audit-only"])
        if rc != 0:
            print(f"  [REJECTED BY AUDIT] {exp_id}\n{out[-600:]}")
            recent_notes.append(f"{exp_id}: failed audit ({out.splitlines()[-1] if out else 'error'})")
            continue

        # 2. Full verified training run
        print(f"  [AUDIT PASS] Training {exp_id} on tier={args.tier}...")
        rc, out = run_cmd(["uv", "run", "python", "-m", "harness.verify", prop_path, "--tier", args.tier])
        if rc != 0:
            print(f"  [TRAIN FAILED] {exp_id}\n{out[-600:]}")
            recent_notes.append(f"{exp_id}: training failed ({out.splitlines()[-1] if out else 'error'})")
            continue

        # 3. Update local leaderboard
        run_cmd(["uv", "run", "python", "-m", "harness.leaderboard", "--tier", args.tier])
        new_frontier = read_frontier()
        entry = next((r for r in new_frontier if r["experiment_id"] == exp_id), None)
        if entry:
            delta = entry["m_flops"] - champion["m_flops"]
            status = "NEW CHAMPION!" if delta > 0 else "below champion"
            print(
                f"  [RESULT] {exp_id}: M(FLOPs)={entry['m_flops']:.2f}x "
                f"(delta={delta:+.2f}x, val_loss={entry['val_loss']:.4f}) -> {status}"
            )
            recent_notes.append(
                f"{exp_id}: M(FLOPs)={entry['m_flops']:.2f}x (val_loss={entry['val_loss']:.4f}, {status})"
            )


if __name__ == "__main__":
    main()
