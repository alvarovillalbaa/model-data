"""T2 bounded JSON handoff, raw identity and exclusive publication."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class GroupSplitCLITests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.input = self.root / "input.json"
        self.output = self.root / "output.json"
        self.request = {"schema": "model-data.group-split-input/v1",
                        "policy": {"equivalence": "exact_bytes", "seed": 9,
                                   "group_counts": {"train": 1, "validation": 0, "test": 1}},
                        "records": [{"record_id": key, "group_id": None, "text": key,
                                     "source_uri": "fixture:" + key, "source_revision": "v1", "license": "MIT"}
                                    for key in ("trainable", "other")]}

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", "-m", "model_data.splits",
                               "--input", str(self.input), *map(str, args)], capture_output=True, timeout=10)

    def test_exclusive_publication_and_raw_hash_are_distinct_from_semantic_order(self):
        raw = json.dumps(self.request).encode()
        self.input.write_bytes(raw)
        first_pin = sha256(raw).hexdigest()
        out = self.cli("--sha256", first_pin, "--output", self.output)
        self.assertEqual((out.returncode, out.stdout), (0, b""), out.stderr)
        raw_output = self.output.read_bytes()
        refused = self.cli("--output", self.output)
        self.assertEqual((refused.returncode, refused.stdout), (2, b""))
        self.assertEqual(self.output.read_bytes(), raw_output)
        self.request["records"].reverse()
        self.input.write_text(json.dumps(self.request), encoding="utf-8")
        second = self.cli()
        self.assertEqual(second.returncode, 0, second.stderr)
        a, b = json.loads(raw_output), json.loads(second.stdout)
        self.assertNotEqual(a.pop("raw_input_sha256"), b.pop("raw_input_sha256"))
        self.assertEqual(a, b)

    def test_wrong_pin_and_duplicate_json_publish_nothing(self):
        self.input.write_text(json.dumps(self.request), encoding="utf-8")
        mismatch = self.cli("--sha256", "0" * 64, "--output", self.output)
        self.assertEqual((mismatch.returncode, mismatch.stdout), (2, b""))
        self.assertIn(b"raw split input SHA-256", mismatch.stderr)
        self.input.write_text('{"schema":"first","schema":"second"}', encoding="utf-8")
        duplicated = self.cli("--output", self.output)
        self.assertEqual((duplicated.returncode, duplicated.stdout), (2, b""))
        self.assertIn(b"duplicate", duplicated.stderr.lower())
        self.assertFalse(self.output.exists())

    def test_lexical_policy_requires_its_versioned_request_and_manifest(self):
        self.request["policy"]["lexical_link"] = {"method": "token_jaccard", "numerator": 1, "denominator": 2}
        self.input.write_text(json.dumps(self.request), encoding="utf-8")
        wrong = self.cli("--output", self.output)
        self.assertEqual((wrong.returncode, wrong.stdout), (2, b""))
        self.assertIn(b"schema and lexical link policy disagree", wrong.stderr)
        self.assertFalse(self.output.exists())

        self.request["schema"] = "model-data.group-split-input/v2"
        raw = json.dumps(self.request).encode()
        self.input.write_bytes(raw)
        ready = self.cli("--sha256", sha256(raw).hexdigest(), "--output", self.output)
        self.assertEqual((ready.returncode, ready.stdout), (0, b""), ready.stderr)
        manifest = json.loads(self.output.read_bytes())
        self.assertEqual(manifest["schema"], "model-data.group-split-manifest/v2")
        self.assertEqual(manifest["lexical_links"], {"pairs_compared": 1, "token_work": 2, "edges": []})

        del self.request["policy"]["lexical_link"]
        self.input.write_text(json.dumps(self.request), encoding="utf-8")
        unpinned_policy = self.cli()
        self.assertEqual((unpinned_policy.returncode, unpinned_policy.stdout), (2, b""))
        self.assertIn(b"schema and lexical link policy disagree", unpinned_policy.stderr)
