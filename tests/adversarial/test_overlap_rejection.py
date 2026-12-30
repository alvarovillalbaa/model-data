"""T2 authored invalid inputs; defensive API checks, no external targets."""

import json
import unittest
from unittest.mock import patch

import model_data.overlap as overlap
from model_data.overlap import OverlapPolicy, TextRecord, analyze_overlap, decode_request


class OverlapRejectionTests(unittest.TestCase):
    def test_invalid_policy_and_native_types_are_rejected(self):
        left = [TextRecord("a", "alpha")]
        for policy in [None, {}, OverlapPolicy("unknown"), OverlapPolicy("exact_bytes", 1, 2),
                       OverlapPolicy("token_jaccard", True, 1), OverlapPolicy("token_jaccard", 0, 1),
                       OverlapPolicy("token_jaccard", 2, 1), OverlapPolicy("token_jaccard", 1, 1001)]:
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                analyze_overlap(left, left, policy=policy)

    def test_duplicate_empty_invalid_unicode_and_oversized_records_reject(self):
        valid = [TextRecord("a", "alpha")]
        cases = [[], [TextRecord("a", "x"), TextRecord("a", "y")], [{"record_id": "a", "text": "x"}],
                 [TextRecord("", "x")], [TextRecord(True, "x")], [TextRecord("a", " \n ")],
                 [TextRecord("a", "\ud800")], [TextRecord("a", "x"*4097)],
                 [TextRecord("a", " ".join("x" for _ in range(257)))],
                 [TextRecord(str(i), "x") for i in range(129)]]
        for invalid in cases:
            with self.subTest(case=str(invalid)[:70]), self.assertRaises(ValueError):
                analyze_overlap(valid, invalid)

    def test_oracle_labels_unknown_schema_duplicate_keys_and_nonfinite_json_reject(self):
        request = {"schema": "lexical-overlap-input/v1", "training": [{"record_id": "a", "text": "x"}],
                   "evaluation": [{"record_id": "b", "text": "x"}],
                   "policy": {"method": "exact_bytes", "numerator": 1, "denominator": 1}}
        for location, key in [(request, "truth"), (request["training"][0], "semantic_id"), (request["policy"], "oracle")]:
            location[key] = "hidden"
            with self.assertRaises(ValueError): decode_request(json.dumps(request).encode())
            del location[key]
        for raw in [b'{"schema":1,"schema":2}', b'{"score":NaN}', b'\xff', b'[]']:
            with self.subTest(raw=raw), self.assertRaises((ValueError, UnicodeError)):
                decode_request(raw)
        request["schema"] = "unknown/v2"
        with self.assertRaises(ValueError): decode_request(json.dumps(request).encode())

    def test_hash_input_work_and_output_budgets_reject(self):
        with self.assertRaises(ValueError): decode_request(b"{}", expected_sha256="0"*64)
        with self.assertRaises(ValueError): decode_request(b"x"*(overlap.MAX_INPUT_BYTES+1))
        left = [TextRecord("a", "one two three")]
        with patch.object(overlap, "MAX_COMPARISON_WORK", 5), self.assertRaises(ValueError):
            analyze_overlap(left, left)
        with patch.object(overlap, "MAX_OUTPUT_BYTES", 1), self.assertRaises(ValueError):
            analyze_overlap(left, left)


if __name__ == "__main__": unittest.main()
