"""T2. Authored local sources and split decisions."""

from hashlib import sha256
import json
import unittest

from model_data.ingest import ingest


class IngestTests(unittest.TestCase):
    def setUp(self):
        rows = [dict(record_id=str(i), group_id=g, source_uri="fixture://one",
                     source_revision="v1", license="authored", text=text)
                for i, (g, text) in enumerate([("a", "Café"), ("b", "Cafe\u0301"),
                                               ("b", "x"), ("c", "sample")])]
        self.raw = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
        self.args = dict(expected_sha256=sha256(self.raw).hexdigest(), licenses=["authored"],
                         min_chars=2, max_chars=8, policy={"equivalence": "exact_bytes", "seed": 1,
                         "group_counts": {"train": 1, "validation": 0, "test": 1}})

    def test_normalize_deduplicate_and_filter(self):
        result = ingest(self.raw, **self.args)
        self.assertEqual(result, ingest(self.raw, **self.args))
        rows = result["lineage"]
        self.assertEqual([r["decision"] for r in rows], ["retained", "duplicate", "length", "retained"])
        self.assertEqual(rows[0]["group_sha256"], rows[2]["group_sha256"])
        self.assertNotEqual(rows[0]["original_sha256"], rows[1]["original_sha256"])
        texts = [s for c in result["corpora"].values() for s in c["documents"]]
        self.assertCountEqual(texts, ["Café", "sample"])

    def test_bad_pin_rights_empty_split_and_invalid_limit(self):
        for change in ({"expected_sha256": "a"*64}, {"licenses": ["other"]}, {"min_chars": 6},
                       {"max_chars": True}):
            with self.assertRaises(ValueError):
                ingest(self.raw, **{**self.args, **change})
