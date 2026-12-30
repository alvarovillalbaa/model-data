"""T2 authored text fixtures; pure lexical logic, no filesystem/network."""

import hashlib
import json
import unittest

from model_data.overlap import OverlapPolicy, TextRecord, analyze_overlap, decode_request


class OverlapTests(unittest.TestCase):
    def test_exact_bytes_ignore_record_ids_and_preserve_split_scope(self):
        left = [TextRecord("same-id", "Alpha beta"), TextRecord("second", "Alpha beta")]
        right = [TextRecord("same-id", "Alpha beta"), TextRecord("case", "alpha beta")]
        report = analyze_overlap(left, right)
        self.assertEqual([(p["training_id"], p["evaluation_id"]) for p in report["candidate_pairs"]],
                         [("same-id", "same-id"), ("second", "same-id")])
        self.assertEqual(report["flagged_evaluation_ids"], ["same-id"])
        self.assertEqual(report["pairs_compared"], 4)
        self.assertEqual(report["candidate_pairs"][0]["training_sha256"], hashlib.sha256(b"Alpha beta").hexdigest())

    def test_normalization_casefolds_and_collapses_whitespace_without_unicode_normalization(self):
        report = analyze_overlap([TextRecord("a", "Straße\tBLUE")],
            [TextRecord("b", "  STRASSE\nblue  ")], policy=OverlapPolicy("normalized_exact"))
        self.assertEqual(report["flagged_evaluation_ids"], ["b"])
        pair = report["candidate_pairs"][0]
        self.assertNotEqual(pair["training_sha256"], pair["evaluation_sha256"])
        different = analyze_overlap([TextRecord("a", "é")], [TextRecord("b", "e\u0301")],
                                    policy=OverlapPolicy("normalized_exact"))
        self.assertEqual(different["candidate_pairs"], [])
        self.assertIn("unicode_version", report["policy"])

    def test_jaccard_is_token_set_similarity_and_threshold_is_exact_rational(self):
        left, right = [TextRecord("a", "red red blue")], [TextRecord("b", "red green")]
        at = analyze_overlap(left, right, policy=OverlapPolicy("token_jaccard", 1, 3))
        above = analyze_overlap(left, right, policy=OverlapPolicy("token_jaccard", 334, 1000))
        self.assertEqual(at["candidate_pairs"][0]["intersection_or_match"], 1)
        self.assertEqual(at["candidate_pairs"][0]["union_or_one"], 3)
        self.assertEqual(above["candidate_pairs"], [])
        self.assertEqual(analyze_overlap([TextRecord("a", "red.")], [TextRecord("b", "red")],
                         policy=OverlapPolicy("token_jaccard"))["candidate_pairs"], [])

    def test_jaccard_exposes_structural_false_positive_and_paraphrase_miss(self):
        evaluation = [TextRecord("q", "the color of e12 is red")]
        structurally_related = analyze_overlap([TextRecord("s", "the color of e30 is red")], evaluation,
                                               policy=OverlapPolicy("token_jaccard", 1, 2))
        semantic_paraphrase = analyze_overlap([TextRecord("p", "today e12 has a hue red")], evaluation,
                                              policy=OverlapPolicy("token_jaccard", 1, 2))
        self.assertEqual(structurally_related["flagged_evaluation_ids"], ["q"])
        self.assertEqual(semantic_paraphrase["flagged_evaluation_ids"], [])
        self.assertIn("no semantic", semantic_paraphrase["interpretation"])

    def test_policy_and_source_changes_have_distinct_identities(self):
        left, right = [TextRecord("a", "RED")], [TextRecord("b", "red")]
        exact = analyze_overlap(left, right)
        normalized = analyze_overlap(left, right, policy=OverlapPolicy("normalized_exact"))
        changed = analyze_overlap([TextRecord("a", "red")], right)
        self.assertEqual(exact["inputs_sha256"], normalized["inputs_sha256"])
        self.assertNotEqual(exact["policy_sha256"], normalized["policy_sha256"])
        self.assertNotEqual(exact["inputs_sha256"], changed["inputs_sha256"])
        self.assertEqual(exact, analyze_overlap(left, right))

    def test_strict_json_request_matches_native_api_without_mutating_input(self):
        request = {"schema": "lexical-overlap-input/v1", "training": [{"record_id": "a", "text": "a b"}],
                   "evaluation": [{"record_id": "b", "text": "a b"}],
                   "policy": {"method": "exact_bytes", "numerator": 1, "denominator": 1}}
        raw = json.dumps(request).encode()
        actual = decode_request(raw, expected_sha256=hashlib.sha256(raw).hexdigest())
        self.assertEqual(actual, analyze_overlap([TextRecord("a", "a b")], [TextRecord("b", "a b")]))
        self.assertEqual(json.dumps(request).encode(), raw)


if __name__ == "__main__": unittest.main()
