"""Local contributor commands. Run from the repository root with python -m scripts.ocm."""

import argparse
import datetime
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from harness import leaderboard as board
from harness.spec import MAX_PARAMS, TIERS, TOKENS_PER_STEP
from harness.verify import sha256_file, verify_harness_manifest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
LOCAL = ROOT / ".ocm"
BASE = "0000_baseline_gpt2"
PARENT = "0003_shift_canon_gated_polar_muon"
RANK = "20261219_codex_rank128"
MANIFEST = ROOT / "data/DATA_MANIFEST.json"
REFERENCE = "21f0bdfe7c601c24db35ec860eba753377de7e08b90ef7ba319dd144ec24c6c7"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def manifest():
    require(
        sha256_file(MANIFEST) == REFERENCE,
        "Unexpected DATA_MANIFEST.json. Check the pinned version.",
    )
    return json.loads(MANIFEST.read_text())["splits"]


def data_check():
    for split, info in manifest().items():
        path = ROOT / "data" / (split + ".bin")
        require(
            path.stat().st_size == 2 * info["tokens"]
            and sha256_file(path) == info["sha256"],
            f"Bad shard: {path}",
        )
        print(f"{split} OK ({info['tokens']:,} tokens)")


def experiment(name):
    require(re.fullmatch(r"[a-z0-9_]{1,96}", name), f"Invalid experiment ID: {name!r}")
    path = EXP / name
    require(
        not path.is_symlink() and not (path / "proposal.py").is_symlink(),
        "Symlinks not allowed",
    )
    return path


def new(name, parent):
    src = experiment(parent) / "proposal.py"
    require(src.is_file(), f"Unknown parent: {parent}")
    path = experiment(datetime.date.today().strftime("%Y%m%d_") + name)
    path.mkdir()
    shutil.copyfile(src, path / "proposal.py")
    (path / "hypothesis.md").write_text(
        f"# {name}\n\nParent `{parent}`\n\n## Mechanism\n\n## Expected gain and tradeoff\n"
    )
    print(path.name)


def validate(path, tier):
    """Consistency checks only. Evidence of origin requires a trusted rerun."""
    cfg = TIERS[tier]
    p = path / f"result_{tier}.json"
    require(not p.is_symlink() and p.stat().st_size <= 1_000_000, f"Invalid file: {p}")
    d = json.loads(p.read_text())

    def check(ok):
        require(ok, f"Inconsistent result: {p}")

    check(d["tier"] == tier and d["experiment_id"] == path.name)
    check(d["harness_sha256"] == verify_harness_manifest())
    check(d["proposal_sha256"] == sha256_file(path / "proposal.py"))
    check(d["data_val_sha256"] == manifest()["val"]["sha256"])
    check(0 < d["params"] <= MAX_PARAMS)
    check([r["seed"] for r in d["runs"]] == list(cfg.seeds))
    f = d["flops"]
    check(0 < f["total_flops_per_step"] < math.inf)
    check(
        f["total_flops_per_step"]
        == f["model_flops_per_token"] * TOKENS_PER_STEP + f["opt_flops_per_step"]
    )
    check(f["total_flops_per_step"] == f["total_flops_per_token"] * TOKENS_PER_STEP)
    for r in d["runs"]:
        h = r["history"]
        check(
            [q["step"] for q in h] == list(range(0, cfg.max_steps + 1, cfg.eval_every))
        )
        last = -1
        for q in h:
            check(q["tokens"] == q["step"] * TOKENS_PER_STEP)
            check(q["total_flops"] == q["step"] * f["total_flops_per_step"])
            check(0 < q["val_loss"] < math.inf and last < q["train_time_s"] < math.inf)
            last = q["train_time_s"]
        check(h[-1]["val_loss"] == r["final_val_loss"] and r["params"] == d["params"])
        check(r["total_train_time_s"] == last)
        check(r["final_test_loss"] is None or 0 < r["final_test_loss"] < math.inf)
    for key, field, digits in [
        ("mean_val_loss", "final_val_loss", 5),
        ("mean_test_loss", "final_test_loss", 5),
        ("mean_train_time_s", "total_train_time_s", 3),
    ]:
        vals = [r[field] for r in d["runs"]]
        check(
            d[key] == (None if None in vals else round(sum(vals) / len(vals), digits))
        )
    return d


def score(source, dest, tier):
    validate(source / BASE, tier)
    for result in source.glob(f"*/result_{tier}.json"):
        validate(result.parent, tier)
    old_dirs = board.EXPERIMENTS_DIR, board.LEADERBOARD_DIR
    try:
        board.EXPERIMENTS_DIR = str(source)
        board.LEADERBOARD_DIR = str(dest)
        board.build_leaderboard(tier)
    finally:
        board.EXPERIMENTS_DIR, board.LEADERBOARD_DIR = old_dirs
    return (dest / "registry.jsonl").read_bytes()


def check_release():
    with tempfile.TemporaryDirectory() as tmp:
        # A merged experiment stays provisional until a maintainer curates it.
        published = Path(tmp) / "published"
        for line in (ROOT / "leaderboard/registry.jsonl").read_text().splitlines():
            src = experiment(json.loads(line)["experiment_id"])
            validate(src, "fast")
            dst = published / src.name
            dst.mkdir(parents=True)
            for name in ("proposal.py", "result_fast.json"):
                shutil.copyfile(src / name, dst / name)
        reg = score(published, Path(tmp), "fast")
        require(
            reg == (ROOT / "leaderboard/registry.jsonl").read_bytes(),
            "Stale fast registry",
        )
        for path in EXP.glob("*/proposal.py"):
            require(
                (path.parent / "hypothesis.md").is_file(), f"Missing hypothesis: {path}"
            )
        print("Fast board matches the measured curves and current code.")


def run(ids, tier, test):
    sources = [experiment(key) for key in dict.fromkeys([BASE, *ids])]
    for src in sources:
        require((src / "proposal.py").is_file(), f"Unknown proposal: {src}")
    data_check()
    LOCAL.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=tier + "-", dir=LOCAL))
    print("Local output:", out, flush=True)
    for src in sources:
        dst = out / "experiments" / src.name
        dst.mkdir(parents=True)
        shutil.copyfile(src / "proposal.py", dst / "proposal.py")
        cmd = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "harness.verify",
            str(dst / "proposal.py"),
            "--tier",
            tier,
        ]
        subprocess.run(cmd + ["--audit-only"], check=True)
        subprocess.run(cmd + (["--eval-test"] if test else []), check=True)
    score(out / "experiments", out, tier)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("data-check")
    subs.add_parser("check")
    create = subs.add_parser("new")
    create.add_argument("name", help="agent_slug")
    create.add_argument("--parent", default=RANK)
    bench = subs.add_parser(
        "compare", help="Train trusted code locally with a fresh baseline"
    )
    bench.add_argument("ids", nargs="+")
    bench.add_argument("--tier", choices=list(TIERS), default="fast")
    bench.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()
    if args.action == "check":
        check_release()
    elif args.action == "data-check":
        data_check()
    elif args.action == "new":
        new(args.name, args.parent)
    else:
        run(args.ids, args.tier, args.eval_test)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as err:
        sys.exit(f"OCM: {err}")
