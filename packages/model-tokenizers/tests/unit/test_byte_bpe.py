"""T1 known-answer checks for the bounded byte-pair implementation."""

from hashlib import sha256
import json
import unittest

from model_tokenizers import compare, load_artifact, train


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


class ByteBPETests(unittest.TestCase):
    def test_known_ascii_merge_and_left_to_right_overlap(self):
        tokenizer = train(["abab"], max_merges=4)
        self.assertEqual(tokenizer.merges, ((97, 98),))
        self.assertEqual(tokenizer.encode("abab"), (263, 263))
        self.assertEqual(tokenizer.decode((263, 263)), "abab")
        overlap = train(["aaa"], max_merges=2)
        self.assertEqual(overlap.merges, ((97, 97),))
        self.assertEqual(overlap.encode("aaa"), (263, 97))
        self.assertEqual(overlap.decode((263, 97)), "aaa")
        self.assertEqual(overlap.decode((97, 263)), "aaa")

    def test_ties_use_id_pairs_and_documents_have_independent_boundaries(self):
        first = train(["cdcd", "abab"], max_merges=2)
        second = train(["abab", "cdcd"], max_merges=2)
        self.assertEqual(first.merges, ((97, 98), (99, 100)))
        self.assertEqual(first.merges, second.merges)
        self.assertNotEqual(first.corpus_sha256, second.corpus_sha256)
        self.assertNotEqual(first.artifact_bytes(), second.artifact_bytes())
        self.assertEqual(train(["a", "b", "a", "b"], max_merges=8).merges, ())

    def test_later_merge_can_reference_an_earlier_symbol(self):
        tokenizer = train(["abababab"], max_merges=3)
        self.assertEqual(tokenizer.merges, ((97, 98), (263, 263)))
        self.assertEqual(tokenizer.encode("abababab"), (264, 264))
        self.assertEqual(tokenizer.decode((264,)), "abab")

    def test_utf8_roundtrip_keeps_raw_text_and_treats_marker_text_as_content(self):
        tokenizer = train(["éé", "  [assistant]  "], max_merges=8)
        for text in ("", "é", "e\u0301", "漢🙂", "  \t\r\n", "[assistant]", "\x00"):
            with self.subTest(text=text):
                ids = tokenizer.encode(text)
                self.assertEqual(tokenizer.decode(ids), text)
                self.assertTrue(set(ids).isdisjoint(range(256, 263)))
        self.assertNotEqual(tokenizer.encode("é"), tokenizer.encode("e\u0301"))

    def test_decoder_rejects_reserved_unknown_and_invalid_utf8_sequences(self):
        tokenizer = train([""], max_merges=0)
        for ids in ((256,), (262,), (263,), (-1,), (True,), (255,), (195,), [1] * 16385):
            with self.subTest(sample=ids[:3]), self.assertRaises(ValueError):
                tokenizer.decode(ids)
        merged = train(["abab"], max_merges=1)
        with self.assertRaisesRegex(ValueError, "decoded text exceeds"):
            merged.decode([263] * 8193)

    def test_deterministic_roundtrip_and_distinct_metadata_projection(self):
        tokenizer = train(["abab"], max_merges=4)
        raw = tokenizer.artifact_bytes()
        digest = sha256(raw).hexdigest()
        self.assertEqual(raw, train(["abab"], max_merges=4).artifact_bytes())
        self.assertEqual(tokenizer.corpus_sha256, sha256(b'["abab"]\n').hexdigest())
        loaded = load_artifact(raw, expected_sha256=digest)
        self.assertEqual(loaded, tokenizer)
        projection = loaded.vocabulary_bytes()
        self.assertEqual(json.loads(projection), {
            "schema": "token-vocabulary/v1", "vocab_size": 264,
            "special_ids": {"system": 256, "user": 257, "assistant": 258, "end": 259,
                            "pad": 260, "start": 261, "bos": 262},
        })
        metadata = loaded.inspect()
        self.assertEqual(metadata["revision"], f"byte-bpe/v1@sha256:{digest}")
        self.assertEqual(metadata["artifact_sha256"], digest)
        self.assertEqual(metadata["vocabulary_sha256"], sha256(projection).hexdigest())
        self.assertNotEqual(metadata["artifact_sha256"], metadata["vocabulary_sha256"])

    def test_same_vocab_shape_can_hide_different_token_meanings(self):
        left = train(["abab"], max_merges=1)
        right = train(["cdcd"], max_merges=1)
        self.assertEqual(left.vocabulary_bytes(), right.vocabulary_bytes())
        self.assertNotEqual(left.inspect()["revision"], right.inspect()["revision"])
        self.assertEqual(left.decode((263,)), "ab")
        self.assertEqual(right.decode((263,)), "cd")

    def test_reload_rejects_hash_schema_training_and_merge_faults(self):
        tokenizer = train(["abab"], max_merges=4)
        raw = tokenizer.artifact_bytes()
        with self.assertRaisesRegex(ValueError, "hash"):
            load_artifact(raw + b" ", expected_sha256=sha256(raw).hexdigest())
        original = json.loads(raw)
        malformed = [
            b'{"schema":"byte-bpe/v1","schema":"byte-bpe/v1"}',
            b"[]", b"\xff", raw + b" ",
            canonical({**original, "schema": "unknown/v1"}),
            canonical({**original, "merges": [[97, 256]]}),
            canonical({**original, "merges": [[97, 263]]}),
            canonical({**original, "merges": [[True, 97]]}),
            canonical({**original, "merges": [[97, 98], [97, 98]]}),
            canonical({**original, "training": {**original["training"], "max_merges": 0}}),
            canonical({**original, "training": {**original["training"], "corpus_sha256": "bad"}}),
            canonical({**original, "training": {**original["training"], "max_merges": 64},
                       "merges": [[97, 97]] + [[i, i] for i in range(263, 277)]}),
        ]
        for bad in malformed:
            with self.subTest(raw_prefix=bad[:24]), self.assertRaises(ValueError):
                load_artifact(bad, expected_sha256=sha256(bad).hexdigest())

    def test_bounds_and_explicit_corpus_validation(self):
        for corpus, max_merges in (([], 0), ("ab", 0), ([1], 0), (["ab"], True),
                                   (["ab"], 65), (["\ud800"], 0), (["é" * 8193], 0),
                                   ([""] * 257, 0)):
            with self.subTest(records=len(corpus), max_merges=max_merges), self.assertRaises(ValueError):
                train(corpus, max_merges=max_merges)
        self.assertEqual(train(["x" * 16384], max_merges=0).encode(""), ())

    def test_comparison_counts_utf8_bytes_code_points_and_empty_denominators(self):
        baseline = train(["éé"], max_merges=0)
        merged = train(["éé"], max_merges=1)
        result = compare(baseline, merged, {"spanish": ["éé", ""], "empty": []})
        spanish = result["slices"]["spanish"]
        self.assertEqual((spanish["documents"], spanish["utf8_bytes"], spanish["code_points"]), (2, 4, 2))
        self.assertEqual(spanish["baseline"], {"tokens": 4, "bytes_per_token": 1.0,
                                               "code_points_per_token": 0.5})
        self.assertEqual(spanish["candidate"], {"tokens": 2, "bytes_per_token": 2.0,
                                                "code_points_per_token": 1.0})
        self.assertEqual(result["slices"]["empty"]["candidate"],
                         {"tokens": 0, "bytes_per_token": None, "code_points_per_token": None})

    def test_comparison_rejects_invalid_slice_structure_and_bounds(self):
        tokenizer = train(["x"], max_merges=0)
        for slices in ([], {}, {" ": ["x"]}, {"x" * 129: []}, {"bad": "ab"},
                       {"large": ["x" * 8193, "y" * 8193]},
                       {str(index): [] for index in range(17)}):
            with self.subTest(slices_type=type(slices).__name__), self.assertRaises(ValueError):
                compare(tokenizer, tokenizer, slices)
