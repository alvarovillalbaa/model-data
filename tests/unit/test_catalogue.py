"""In-memory checks for the larger predeclared reference catalogue."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

from model_data.catalogue import prepare_catalogue, verify_view


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def pin(raw):
    return sha256(raw).hexdigest()


class FixtureTokenizer:
    """Only the plain BMP characters in these authored tests require encoding."""
    special = dict(zip(("system", "user", "assistant", "end", "pad", "start", "bos"), range(7)))

    def __init__(self):
        self.calls = []

    def artifact_bytes(self):
        return canonical(dict(schema="utf16-escaped/v1", encoding="utf-16-be", normalization="identity",
                              vocab_size=65536, special_ids=self.special, escape_id=7, literal_offset=8,
                              training=None, license="MIT"))

    def vocabulary_bytes(self):
        return canonical(dict(schema="token-vocabulary/v1", special_ids=self.special, vocab_size=65536))

    def encode(self, text):
        self.calls.append(text)
        return tuple(map(ord, text))

    def decode(self, tokens):
        return "".join(map(chr, tokens))


def record(name, split, text):
    return dict(record_id=name, group_id=f"family-{split}", source_uri=f"urn:authored:{split}",
                source_revision="v1", license="MIT", language="en", domain="fiction", split=split,
                permission=dict(status="permission_confirmed", basis="Authored fixture", allowed_uses=[split]),
                text=text, text_sha256=pin(text.encode()))


class CatalogueTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FixtureTokenizer()
        identity = json.loads((Path(__file__).parents[2] / "examples/reference.json").read_bytes())["tokenizer"]
        self.rows = [record("t1", "train", "Blue"), record("t2", "train", "orange"),
                     record("v", "validation", "Red"), record("p1", "calibration", "Protected A"),
                     record("p2", "test", "Protected B")]
        self.spec = dict(schema="model-data.catalogue/v1", revision="fixture-v1", tokenizer=identity,
                         sequence_length=512, records=self.rows)

    def build(self):
        raw = canonical(self.spec)
        return prepare_catalogue(raw, expected_sha256=pin(raw), tokenizer=self.tokenizer)

    def test_explicit_views_and_protected_text(self):
        result = self.build()
        self.assertEqual(self.tokenizer.calls, ["Blue", "orange", "Red"])
        self.assertEqual(result.train[0], ("t1", (66, 108, 117, 101, 3)))
        self.assertEqual(result.validation, (("v", (82, 101, 100, 3)),))
        report = result.manifest
        self.assertEqual(result.sha256, pin(canonical(report)))
        self.assertEqual(set(report["splits"]), {"train", "validation"})
        self.assertEqual(set(report["partition_sha256"]), {"train", "validation", "calibration", "test"})
        self.assertNotIn("Protected", str(report))
        self.assertNotIn("urn:authored:calibration", str(report))
        self.assertNotIn("Protected", repr(result))
        report["revision"] = "changed"
        self.assertNotEqual(report, result.manifest)

    def test_complete_engineering_exposure_without_disk_shards(self):
        self.rows[:2] = [record(f"t{i}", "train", f"{i:04d} " + "x" * 506) for i in range(2048)]
        result = self.build()
        train = result.manifest["splits"]["train"]
        self.assertEqual(train["records"], 2048)
        self.assertEqual(train["full_length_records"], 2048)
        self.assertEqual(train["non_padding_tokens"], 1048576)
        self.assertEqual(len(result.train[-1][1]), 512)
        self.assertEqual(result.train[-1][1][-1], 3)
        self.assertEqual(len(self.tokenizer.calls), 2049)
        for totals in train["weights"].values():
            self.assertEqual(sum(totals.values()), 1048576)

    def test_exposure_order_and_weights_have_distinct_pins(self):
        first = self.build()
        self.assertEqual(first, self.build())
        self.rows[0], self.rows[1] = self.rows[1], self.rows[0]
        second = self.build()
        a = first.manifest["splits"]["train"]
        b = second.manifest["splits"]["train"]
        self.assertEqual(a["content_sha256"], b["content_sha256"])
        self.assertNotEqual(a["order_sha256"], b["order_sha256"])
        self.assertNotEqual(a["exposure_sha256"], b["exposure_sha256"])
        self.assertEqual(a["weights_sha256"], b["weights_sha256"])
        self.rows[0].update(language="es", domain="weather", source_uri="urn:authored:second-source")
        c = self.build().manifest["splits"]["train"]
        self.assertEqual(b["exposure_sha256"], c["exposure_sha256"])
        self.assertNotEqual(b["weights_sha256"], c["weights_sha256"])
        self.assertEqual(c["weights"]["language"], {"en": 5, "es": 7})
        self.assertEqual(c["weights"]["domain"]["weather"], 7)
        self.assertEqual(c["weights"]["source_uri"]["urn:authored:second-source"], 7)

    def test_dedup_checks_all_aliases_before_filtering(self):
        alias = record("alias", "train", "  ＢＬＵＥ  ")
        self.rows.append(alias)
        result = self.build()
        self.assertEqual(result.manifest["deduplicated"], 1)
        self.assertEqual([r[0] for r in result.train], ["t1", "t2"])
        self.tokenizer.calls.clear()
        alias.update(group_id="family-test")
        with self.assertRaisesRegex(ValueError, "group leakage"):
            self.build()
        self.assertEqual(self.tokenizer.calls, [])

    def test_cross_partition_conflicts_before_encoding(self):
        for change in (dict(group_id="Family-TRAIN"), dict(source_uri="urn:authored:train"),
                       dict(text=" ORANGE ", text_sha256=pin(b" ORANGE ")), dict(record_id="t2")):
            original = self.rows[-1]
            self.rows[-1] = {**original, **change}
            with self.assertRaises(ValueError):
                self.build()
            self.rows[-1] = original
        self.assertEqual(self.tokenizer.calls, [])

    def test_unresolved_provenance_and_unapproved_uses(self):
        permission = self.rows[-1]["permission"]
        for bad in (dict(text_sha256="b" * 64), dict(source_revision="latest"), dict(license="pending"),
                    dict(source_uri="local path"), dict(permission=dict(permission, status="pending")),
                    dict(permission=dict(permission, allowed_uses=["train"])),
                    dict(permission=dict(permission, allowed_uses=["test", "test"])),
                    dict(permission=dict(permission, basis="unknown"))):
            original = self.rows[-1]
            self.rows[-1] = {**original, **bad}
            with self.assertRaises(ValueError):
                self.build()
            self.rows[-1] = original
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "four predeclared"):
            self.build()
        self.assertEqual(self.tokenizer.calls, [])

    def test_document_and_tokenizer_boundaries(self):
        self.rows[0] = record("t1", "train", "x" * 512)
        with self.assertRaisesRegex(ValueError, "fit 512"):
            self.build()
        self.rows[0] = record("t1", "train", "\x03x")
        with self.assertRaisesRegex(ValueError, "control or invalid"):
            self.build()
        self.rows[0] = record("t1", "train", "x")
        self.tokenizer.decode = lambda _: "unrelated text"
        with self.assertRaisesRegex(ValueError, "round trip"):
            self.build()
        self.tokenizer.artifact_bytes = lambda: b"another artifact"
        with self.assertRaisesRegex(ValueError, "tokenizer bytes"):
            self.build()
        self.spec["tokenizer"]["vocabulary_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "identity"):
            self.build()

    def test_input_identity_and_duplicate_keys(self):
        raw = canonical(self.spec)
        with self.assertRaises(ValueError):
            prepare_catalogue(raw, expected_sha256="0" * 64, tokenizer=self.tokenizer)
        duplicate = b'{"revision":"shadow",' + raw[1:]
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            prepare_catalogue(duplicate, expected_sha256=pin(duplicate), tokenizer=self.tokenizer)
        self.assertFalse(self.tokenizer.calls)

    def test_replay_rejects_replacement_reorder_and_padding(self):
        data = self.build()
        args = dict(manifest=data.manifest, expected_sha256=data.sha256, split="train")
        self.assertEqual(verify_view(data.train, **args)["non_padding_tokens"], 12)
        for corrupt in (data.validation, data.train[::-1], data.train[:1], (None,),
                        (("t1", (66, 108, 117, 102, 3)), data.train[1]),
                        (("t1", (66, 108, 117, 101, 4)), data.train[1])):
            with self.assertRaises(ValueError):
                verify_view(corrupt, **args)
        with self.assertRaises(ValueError):
            verify_view(data.train, **dict(args, split="calibration"))
        changed = deepcopy(data.manifest)
        changed["splits"]["train"]["weights"]["language"]["en"] = 0
        with self.assertRaises(ValueError):
            verify_view(data.train, **dict(args, manifest=changed))


if __name__ == "__main__":
    unittest.main()
