"""Release checks use saved curves and temporary directories. No accelerator required."""

import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import swarm_worker
from scripts import check_submission, ocm, plot_frontier


class LaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_published_snapshot(self):
        with contextlib.redirect_stdout(io.StringIO()):
            ocm.check_release()
        svg = plot_frontier.chart()
        ElementTree.fromstring(svg)
        self.assertEqual(svg, (ocm.ROOT / "leaderboard/frontier.svg").read_text())
        rows = [
            json.loads(line)
            for line in (ocm.ROOT / "leaderboard/registry.jsonl")
            .read_text()
            .splitlines()
        ]
        self.assertIn(f"{max(r['m_flops'] for r in rows):.2f}×", svg)

    def test_wrong_code_fails_closed(self):
        path = self.root / ocm.RANK
        shutil.copytree(ocm.EXP / ocm.RANK, path)
        ocm.validate(path, "fast")
        (path / "proposal.py").write_text("# changed")
        with self.assertRaises(ValueError):
            ocm.validate(path, "fast")

    def test_new_never_overwrites(self):
        shutil.copytree(ocm.EXP / ocm.RANK, self.root / ocm.RANK)
        with (
            patch.object(ocm, "EXP", self.root),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            ocm.new("ada_rank192", ocm.RANK)
            with self.assertRaises(FileExistsError):
                ocm.new("ada_rank192", ocm.RANK)
            with self.assertRaises(ValueError):
                ocm.new("../bad", ocm.RANK)

    def test_submission_scope(self):
        def git(*args):
            subprocess.run(
                ["git", *args], cwd=self.root, capture_output=True, check=True
            )

        git("init", "-q")
        git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            "base",
        )
        exp = self.root / "experiments"
        src = ocm.EXP / ocm.RANK
        dst = exp / ocm.RANK
        dst.mkdir(parents=True)
        for file in ("proposal.py", "hypothesis.md", "result_fast.json"):
            shutil.copyfile(src / file, dst / file)
        git("add", "experiments")
        with (
            patch.object(check_submission, "ROOT", self.root),
            patch.object(ocm, "EXP", exp),
        ):
            check_submission.check("HEAD")
            dst.rename(self.root / "unstaged")
            check_submission.check("HEAD", materialize=True)
            self.assertEqual(
                (dst / "proposal.py").read_bytes(), (src / "proposal.py").read_bytes()
            )
            (self.root / "README.md").write_text("unrelated change")
            git("add", "README.md")
            with self.assertRaises(ValueError):
                check_submission.check("HEAD")

    def test_worker_drafts_only(self):
        reply = "SLUG: test\n```markdown\n# Test\n```\n```python\n# example\n```"
        with (
            patch.object(swarm_worker, "EXPERIMENTS_DIR", str(self.root)),
            patch.object(swarm_worker, "call_llm", return_value=reply),
            patch.object(swarm_worker, "run_cmd") as runner,
            patch.object(sys, "argv", ["worker", "--iterations", "1"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            swarm_worker.main()
            runner.assert_not_called()
        self.assertEqual(len(list(self.root.glob("*/proposal.py"))), 1)

    def test_worker_rejects_missing_code(self):
        with self.assertRaises(ValueError):
            swarm_worker.extract_tagged_blocks("SLUG: incomplete")
