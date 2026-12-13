from __future__ import annotations

from pathlib import Path
import unittest


class SetupScriptTests(unittest.TestCase):
    def test_ubuntu24_setup_script_uses_unix_line_endings(self) -> None:
        script = (
            Path(__file__).resolve().parents[1]
            / "scripts"
            / "setup_ubuntu24_rpi.sh"
        )
        raw = script.read_bytes()

        self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"))
        self.assertNotIn(b"\r", raw)
        self.assertNotIn(b"\r\n", raw)


if __name__ == "__main__":
    unittest.main()
