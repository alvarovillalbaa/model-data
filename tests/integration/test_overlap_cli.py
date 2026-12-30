"""T2 authored files; real source CLI and exclusive-publication seams."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import model_data.overlap as overlap


class OverlapCliTests(unittest.TestCase):
    def setUp(self):
        self.owned = tempfile.TemporaryDirectory(prefix="overlap-cli-t2-")
        self.addCleanup(self.owned.cleanup)
        self.root = Path(self.owned.name)
        self.input = self.root / "input.json"; self.output = self.root / "output.json"
        self.raw = json.dumps({"schema": "lexical-overlap-input/v1",
            "training": [{"record_id": "train", "text": "Alpha beta"}],
            "evaluation": [{"record_id": "eval", "text": "alpha beta"}],
            "policy": {"method": "normalized_exact", "numerator": 1, "denominator": 1}}).encode()
        self.input.write_bytes(self.raw)

    def call(self, *extra):
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(Path(overlap.__file__).resolve().parents[1])
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        flags = ["-I", "-B"] if sys.flags.isolated else ["-B"]
        return subprocess.run([sys.executable, *flags, "-m", "model_data.overlap",
            "--input", str(self.input), *map(str, extra)], cwd=self.root,
            env=environment, capture_output=True, timeout=15)

    def test_real_cli_binds_raw_bytes_and_matches_native_report(self):
        result = self.call("--sha256", hashlib.sha256(self.raw).hexdigest(), "--output", self.output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, b"")
        report = json.loads(self.output.read_bytes())
        expected = overlap.decode_request(self.raw)
        self.assertEqual(report.pop("raw_input_sha256"), hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(report, expected)
        stdout = self.call()
        self.assertEqual(stdout.returncode, 0, stdout.stderr)
        self.assertEqual(stdout.stdout, self.output.read_bytes())
        self.assertEqual(list(self.root.glob(".overlap-*")), [])

    def test_existing_output_and_symlink_are_preserved(self):
        self.output.write_bytes(b"owned existing content")
        failed = self.call("--output", self.output)
        self.assertEqual(failed.returncode, 2)
        self.assertEqual(self.output.read_bytes(), b"owned existing content")
        link = self.root / "link.json"; link.symlink_to(self.output)
        self.assertEqual(self.call("--output", link).returncode, 2)
        self.assertTrue(link.is_symlink())
        self.assertEqual(self.output.read_bytes(), b"owned existing content")
        self.assertEqual(list(self.root.glob(".overlap-*")), [])

    def test_invalid_or_changed_input_publishes_nothing(self):
        mismatch = self.call("--sha256", "0"*64, "--output", self.output)
        self.assertEqual(mismatch.returncode, 2)
        self.assertEqual(mismatch.stdout, b"")
        self.assertFalse(self.output.exists())
        self.input.write_bytes(b'{"schema":1,"schema":2}')
        invalid = self.call("--output", self.output)
        self.assertEqual(invalid.returncode, 2)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".overlap-*")), [])

    def test_publication_error_and_output_budget_leave_no_partial_file(self):
        for target, value in (("MAX_OUTPUT_BYTES", 1), ("os.link", OSError("authored link failure"))):
            patched = patch.object(overlap, target, value) if target == "MAX_OUTPUT_BYTES" else patch.object(overlap.os, "link", side_effect=value)
            with patched, contextlib.redirect_stderr(io.StringIO()):
                result = overlap.main(["--input", str(self.input), "--output", str(self.output)])
            self.assertEqual(result, 2)
            self.assertFalse(self.output.exists())
            self.assertEqual(list(self.root.glob(".overlap-*")), [])


if __name__ == "__main__": unittest.main()
