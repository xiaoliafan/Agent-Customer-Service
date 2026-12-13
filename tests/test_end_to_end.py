from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class EndToEndTests(unittest.TestCase):
    def test_demo_generates_all_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            env = {**os.environ, "PYTHONPATH": "src"}
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cseval",
                    "demo",
                    "--output-dir",
                    temp_dir,
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            output = Path(temp_dir)
            expected = {
                "index.html",
                "report.md",
                "rag_evaluation.json",
                "judge_calibration.json",
                "rag_predictions.jsonl",
                "run_manifest.json",
                "summary.json",
            }
            self.assertTrue(expected.issubset({item.name for item in output.iterdir()}))
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(summary["rag"]["hit_at_k"], 0.85)
            self.assertIn("case_pass_rate", summary["rag"])
            self.assertIn("badcase_status", summary["rag"])
            self.assertIn("source_tree_sha256", summary["provenance"])
            self.assertIn(summary["judge"]["status"], {"strong", "acceptable", "moderate", "weak"})
            manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("provenance", manifest["run_metadata"])
            self.assertIn("summary.json", manifest["artifacts"])
            self.assertNotIn("preview-desktop.png", manifest["artifacts"])
            for artifact in manifest["artifacts"]:
                self.assertTrue((output / artifact).is_file(), artifact)


if __name__ == "__main__":
    unittest.main()
