"""Validate the staged submission relative to a trusted base without running a proposal."""

import argparse
import re
import subprocess
import sys

from harness.audit import audit_proposal
from scripts.ocm import ROOT, experiment, require, validate


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def check(base):
    rev = (
        git("rev-parse", "--verify", "--end-of-options", base + "^{commit}")
        .decode()
        .strip()
    )
    changes = (
        git("diff", "--cached", "--no-renames", "--name-status", "-z", rev, "--")
        .decode()
        .split("\0")[:-1]
    )
    require(bool(changes), "Stage one new experiment first")
    folders = set()
    files = set()
    for status, name in zip(changes[::2], changes[1::2], strict=True):
        m = re.fullmatch(r"experiments/([0-9]{8}_[a-z0-9_]+)/([a-z0-9_.]+)", name)
        require(
            status == "A" and m is not None,
            f"Only new experiment files allowed: {name!r}",
        )
        folders.add(m[1])
        files.add(m[2])
        require(
            git("ls-files", "--stage", "--", name).startswith(b"100644 "),
            "Regular files only",
        )
        path = ROOT / name
        require(
            not path.is_symlink()
            and path.stat().st_size <= 1_000_000
            and path.read_bytes() == git("show", ":" + name),
            f"Restage {name}",
        )
    require(len(folders) == 1, "Submit one experiment")
    path = experiment(folders.pop())
    require(
        not git("ls-tree", rev, "--", str(path.relative_to(ROOT))),
        "Experiment folder already exists",
    )
    required = {"hypothesis.md", "proposal.py", "result_fast.json"}
    require(
        required <= files <= required | {"result_standard.json"},
        "Include proposal, hypothesis and fast result. Standard is optional.",
    )
    require((path / "hypothesis.md").read_text().strip(), "Empty hypothesis")
    result = audit_proposal(str(path / "proposal.py"))
    require(result.ok, str(result.errors))
    validate(path, "fast")
    if "result_standard.json" in files:
        validate(path, "standard")
    print(
        f"Submission structure and recorded curves OK: {path.name}. Independent reproduction required."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        default="HEAD",
        help="Trusted base commit, default HEAD for staged files",
    )
    try:
        check(parser.parse_args().base)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        sys.exit(f"Submission rejected: {e}")
