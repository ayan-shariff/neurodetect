"""Configuration regression checks."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
APPROVED_TEMP = Path(os.environ.get(
    "NEURODETECT_TEST_TEMP",
    Path.home() / "AppData" / "Local" / "Temp" / "opencode",
))
TEST_SECRET = APPROVED_TEMP / "neurodetect_test_secret_key"


class ConfigTest(unittest.TestCase):
    def tearDown(self):
        if TEST_SECRET.exists():
            TEST_SECRET.unlink()

    def _read_key_from_fresh_process(self):
        env = os.environ.copy()
        env.pop("SECRET_KEY", None)
        env["NEURODETECT_SECRET_FILE"] = str(TEST_SECRET)
        result = subprocess.run(
            [sys.executable, "-c", "from config import Config; print(Config.SECRET_KEY)"],
            cwd=ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    def test_local_secret_is_generated_and_persisted(self):
        first = self._read_key_from_fresh_process()
        second = self._read_key_from_fresh_process()

        self.assertGreaterEqual(len(first), 40)
        self.assertEqual(second, first)
        self.assertEqual(TEST_SECRET.read_text(encoding="utf-8"), first)


if __name__ == "__main__":
    unittest.main(verbosity=2)
