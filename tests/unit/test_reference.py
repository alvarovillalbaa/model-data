"""T2 synthetic source and pinned-reference boundaries without optional backends."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from model_data.reference import load_reference, prepare_reference, write_reference


def pin(raw):
    return sha256(raw).hexdigest()


class TestEncoder:
    """An independent toy encoder for the generic caller-supplied interface."""

    def artifact_bytes(self):
        return b"fixture mapping v1"

    def vocabulary_bytes(self):
        return json.dumps({"schema": "token-vocabulary/v1", "vocab_size": 65536,
                           "special_ids": dict(zip(("system", "user", "assistant", "end", "pad", "start", "bos"),
                                                   range(7)))}).encode()

    def encode(self, text):
        return tuple(v + 32 for v in text.encode())

    def decode(self, tokens):
        return bytes(v - 32 for v in tokens).decode()


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2] / "examples" / "reference.json"
        self.spec = json.loads(path.read_bytes())
        self.encoder = TestEncoder()
        artifact = pin(self.encoder.artifact_bytes())
        self.spec["tokenizer"].update(sha256=artifact, revision="fixture/v1@sha256:" + artifact,
                                      vocabulary_sha256=pin(self.encoder.vocabulary_bytes()))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "new"

    def build(self):
        self.raw = json.dumps(self.spec).encode()
        return prepare_reference(self.raw, expected_sha256=pin(self.raw), tokenizer=self.encoder)

    def test_roundtrip_matches_original_source_and_all_files(self):
        first = self.build()
        digest = write_reference(first, self.root)
        for source in (None, self.raw):
            actual = load_reference(self.root, expected_sha256=digest, tokenizer=self.encoder, source=source)
            self.assertEqual(actual, first)
        with self.assertRaises(FileExistsError):
            write_reference(first, self.root)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_reference(self.root, expected_sha256="0" * 64, tokenizer=self.encoder)
        with self.assertRaisesRegex(ValueError, "source size"):
            load_reference(self.root, expected_sha256=digest, tokenizer=self.encoder, source=self.raw + b" ")

    def test_derived_labels_belong_to_trainer_only(self):
        bundle = self.build()
        retained = set()
        for role, expected in (("train", 3), ("validation", 1)):
            info = bundle.manifest["splits"][role]
            self.assertEqual(info["records"], expected)
            self.assertEqual(sum(info["weights"]["language"].values()), info["non_padding_tokens"])
            for line in bundle.files[info["manifest"]].splitlines():
                row = json.loads(line)
                shard = json.loads(bundle.files[row["path"]])
                self.assertNotIn("labels", shard)
                self.assertEqual(len(shard["tokens"]), 512)
                self.assertEqual(shard["tokens"].count(3), row["records"])
                self.assertEqual(shard["tokens"][row["non_padding_tokens"]:], [4] * row["padding_tokens"])
                for document in shard["documents"]:
                    start = document["offset"]
                    end = start + document["tokens_including_eos"] - 1
                    self.assertEqual(shard["tokens"][end], 3)
                    text = self.encoder.decode(shard["tokens"][start:end])
                    self.assertEqual(pin(text.encode()), document["text_sha256"])
                    self.assertNotIn(document["record_id"], retained)
                    retained.add(document["record_id"])
        self.assertEqual(len(retained), 4)
        for row in self.spec["records"]:
            if row["record_id"] not in retained:
                self.assertFalse(any(row["record_id"].encode() in raw for raw in bundle.files.values()))

    def test_wrong_tokenizer_damaged_payloads_and_extra_files_refused(self):
        bundle = self.build()
        digest = write_reference(bundle, self.root)

        def reload():
            return load_reference(self.root, expected_sha256=digest, tokenizer=self.encoder)

        for name, raw in bundle.files.items():
            path = self.root / name
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                reload()
            path.write_bytes(raw)
        for name in ("unregistered", "data/manifests/manifest.json"):
            extra = self.root / name
            extra.write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "unexpected reference"):
                reload()
            extra.unlink()
        self.encoder.encode = lambda text: [42]
        with self.assertRaisesRegex(ValueError, "reproduce"):
            reload()
        self.encoder.artifact_bytes = lambda: b"another backend"
        with self.assertRaisesRegex(ValueError, "tokenizer bytes"):
            reload()

    def test_no_follow_of_linked_artifact(self):
        bundle = self.build()
        digest = write_reference(bundle, self.root)
        target = self.root / "data/tokenizer/tokenizer_v001"
        linked = self.root.parent / "other"
        target.rename(linked)
        target.symlink_to(linked)
        with self.assertRaisesRegex(ValueError, "unexpected reference"):
            load_reference(self.root, expected_sha256=digest, tokenizer=self.encoder)

    def test_changed_text_rights_and_counts_fail_before_encoding(self):
        original = deepcopy(self.spec)
        self.encoder.encode = lambda text: self.fail("encoding before admission")
        for change in ({"text": "replacement"}, {"permission": {"status": "pending", "basis": "unknown",
                                                                 "allowed_uses": ["train"]}},
                       {"permission": {"status": "permission_confirmed", "basis": "test",
                                       "allowed_uses": []}}):
            self.spec = deepcopy(original)
            self.spec["records"][0].update(change)
            with self.assertRaises(ValueError):
                self.build()
        self.spec = deepcopy(original)
        for row in self.spec["records"]:
            row["permission"]["allowed_uses"] = ["train"]
        with self.assertRaisesRegex(ValueError, "lacks permission"):
            self.build()
        self.spec = deepcopy(original)
        self.spec["family_counts"]["calibration"] = 0
        with self.assertRaisesRegex(ValueError, "at least one family"):
            self.build()

    def test_group_before_filter_and_no_duplicate_reassignment(self):
        alias = deepcopy(self.spec["records"][0])
        alias["record_id"] = "alias"
        alias["group_id"] = "another"
        alias["text"] = alias["text"].upper()
        alias["text_sha256"] = pin(alias["text"].encode())
        self.spec["records"].append(alias)
        bundle = self.build()
        self.assertEqual(bundle.manifest["deduplicated"], 1)
        self.spec["records"][-1]["group_id"] = self.spec["records"][1]["group_id"]
        with self.assertRaisesRegex(ValueError, "connected groups"):
            self.build()

    def test_fragments_and_cross_document_truncation_are_refused(self):
        for i, record in enumerate(self.spec["records"]):
            record["text"] = chr(65 + i) * 512
            record["text_sha256"] = pin(record["text"].encode())
        with self.assertRaisesRegex(ValueError, "token limit"):
            self.build()
        self.spec["sequence_length"] = 2048
        self.assertEqual(self.build().manifest["splits"]["train"]["non_padding_tokens"], 3 * 513)

    def test_no_mutated_publication(self):
        bundle = self.build()
        bundle.files["../escaped"] = b"unexpected"
        with self.assertRaisesRegex(ValueError, "changed"):
            write_reference(bundle, self.root)
        self.assertFalse(self.root.exists())

    def test_inconsistent_layout_with_new_inventory_pin_is_refused(self):
        bundle = self.build()
        bundle.manifest["splits"]["train"]["non_padding_tokens"] += 1
        digest = write_reference(bundle, self.root)
        with self.assertRaisesRegex(ValueError, "split summary"):
            load_reference(self.root, expected_sha256=digest, tokenizer=self.encoder)
