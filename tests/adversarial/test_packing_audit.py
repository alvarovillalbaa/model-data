"""T2: local layout manipulation and strict bounded-input rejection."""

import copy
from dataclasses import replace
from hashlib import sha256
import unittest

from model_data import ChatExample, ChatMessage, PackingPolicy, TokenVocabulary, audit_layout, load_tokenizer_artifact, pack_examples


VOCABULARY = TokenVocabulary(32, 1, 2, 3, 4, 0, 5, 6)
POLICY = PackingPolicy(block_size=12, max_example_tokens=12, include_bos=True, supervise_message_end=True)
EXAMPLES = (ChatExample("a", (ChatMessage("user", (10,)), ChatMessage("assistant", (11,)))),
            ChatExample("b", (ChatMessage("assistant", (12,)),)))


class PackingAuditRejectionTests(unittest.TestCase):
    def test_visibility_target_origin_position_identity_and_coverage_faults(self):
        baseline = pack_examples(EXAMPLES, vocabulary=VOCABULARY, policy=POLICY).to_dict()
        mutations = []
        def change(name, path, value):
            candidate = copy.deepcopy(baseline)
            destination = candidate
            for key in path[:-1]:
                destination = destination[key]
            destination[path[-1]] = value
            mutations.append((name, candidate))
        change("future attention", ("blocks", 0, "attention_mask", 0, 1), True)
        change("cross-example attention", ("blocks", 0, "attention_mask", 7, 0), True)
        change("padding attention", ("blocks", 0, "attention_mask", 11, 0), True)
        change("prompt removed from context", ("blocks", 0, "attention_mask", 5, 1), False)
        change("integer attention bool", ("blocks", 0, "attention_mask", 0, 0), 1)
        change("cross-example target", ("blocks", 0, "targets", 6), 6)
        change("padding target", ("blocks", 0, "targets", 11), 10)
        change("unshifted supervision", ("blocks", 0, "targets", 4), -100)
        change("control target", ("blocks", 0, "targets", 0), 2)
        change("wrong content", ("blocks", 0, "token_ids", 2), 31)
        change("boolean token ID", ("blocks", 0, "token_ids", 0), True)
        change("nonreset position", ("blocks", 0, "position_ids", 7), 7)
        change("wrong origin", ("blocks", 0, "origins", 2, "example_id"), "b")
        change("wrong local position", ("blocks", 0, "origins", 2, "local_position"), 20)
        change("wrong role", ("blocks", 0, "origins", 2, "role"), "assistant")
        change("wrong kind", ("blocks", 0, "origins", 2, "kind"), "padding")
        change("missing example", ("examples",), baseline["examples"][:1])
        change("wrong truncation", ("examples", 0, "original_length"), 100)
        change("wrong vocabulary", ("vocabulary", "end_id"), 9)
        change("wrong policy", ("policy", "supervision"), "all_content")
        change("invented artifact", ("tokenizer",), {"sha256": "0" * 64, "revision": "invented"})
        change("unknown schema", ("schema",), "packed-chat/v0")
        for name, candidate in mutations:
            with self.subTest(fault=name):
                report = audit_layout(candidate, EXAMPLES, vocabulary=VOCABULARY, policy=POLICY)
                self.assertFalse(report.passed, report.to_dict())
                self.assertTrue(report.violations)

    def test_bad_candidate_shapes_and_unknown_fields_fail_closed(self):
        baseline = pack_examples(EXAMPLES, vocabulary=VOCABULARY, policy=POLICY).to_dict()
        for candidate in (None, [], {**baseline, "ignored": True}, {**baseline, "blocks": []},
                          {**baseline, "blocks": baseline["blocks"] * 129}):
            self.assertFalse(audit_layout(candidate, EXAMPLES, vocabulary=VOCABULARY, policy=POLICY).passed)
        changed = copy.deepcopy(baseline)
        changed["blocks"][0]["ignored"] = True
        self.assertFalse(audit_layout(changed, EXAMPLES, vocabulary=VOCABULARY, policy=POLICY).passed)

    def test_duplicate_ids_mutable_containers_invalid_roles_and_ids_rejected(self):
        bad = (
            (), EXAMPLES * 65, (EXAMPLES[0], EXAMPLES[0]),
            (replace(EXAMPLES[0], example_id=""),),
            (replace(EXAMPLES[0], example_id="\ud800"),),
            (replace(EXAMPLES[0], messages=[]),),
            (replace(EXAMPLES[0], messages=()),),
            (replace(EXAMPLES[0], messages=(ChatMessage("unknown", (10,)),)),),
            (replace(EXAMPLES[0], messages=(ChatMessage("assistant", [10]),)),),
            (replace(EXAMPLES[0], messages=(ChatMessage("assistant", (True,)),)),),
            (replace(EXAMPLES[0], messages=(ChatMessage("assistant", (1.0,)),)),),
            (replace(EXAMPLES[0], messages=(ChatMessage("assistant", (float("nan"),)),)),),
            (replace(EXAMPLES[0], messages=(ChatMessage("assistant", (32,)),)),),
            (replace(EXAMPLES[0], messages=(ChatMessage("assistant", (-1,)),)),),
            (replace(EXAMPLES[0], messages=(ChatMessage("assistant", (10,) * 257),)),),
            (replace(EXAMPLES[0], messages=(ChatMessage("assistant", ()),) * 65),),
        )
        for examples in bad:
            with self.subTest(examples=repr(examples)[:80]):
                with self.assertRaises(ValueError):
                    pack_examples(examples, vocabulary=VOCABULARY, policy=POLICY)

    def test_policy_and_vocabulary_bounds_are_strict(self):
        for chosen in (replace(POLICY, block_size=True), replace(POLICY, block_size=129),
                       replace(POLICY, block_size=0), replace(POLICY, max_example_tokens=13),
                       replace(POLICY, include_bos=1), replace(POLICY, supervise_message_end=1),
                       replace(POLICY, template="invented"), replace(POLICY, padding_side="middle"),
                       replace(POLICY, supervision="none")):
            with self.assertRaises(ValueError):
                pack_examples(EXAMPLES, vocabulary=VOCABULARY, policy=chosen)
        for vocabulary in (replace(VOCABULARY, vocab_size=True), replace(VOCABULARY, pad_id=True),
                           replace(VOCABULARY, end_id=32), replace(VOCABULARY, end_id=3),
                           replace(VOCABULARY, pad_id=2), replace(VOCABULARY, bos_id=None)):
            with self.assertRaises(ValueError):
                pack_examples(EXAMPLES, vocabulary=vocabulary, policy=POLICY)
        with self.assertRaises(ValueError):
            pack_examples(EXAMPLES, vocabulary=replace(VOCABULARY, start_id=None), policy=replace(POLICY, template="delimited"))

    def test_artifact_hash_mapping_revision_and_raw_input_are_checked(self):
        raw = b'{"schema":"token-vocabulary/v1","vocab_size":32,"special_ids":{"system":1,"user":2,"assistant":3,"end":4,"pad":0,"start":5,"bos":6}}'
        artifact = load_tokenizer_artifact(raw, expected_sha256=sha256(raw).hexdigest(), revision="fixture/v1")
        with self.assertRaises(ValueError):
            load_tokenizer_artifact(raw, expected_sha256="0" * 64, revision="fixture/v1")
        for bad in (replace(artifact, raw_bytes=raw + b" "), replace(artifact, revision=""),
                    replace(artifact, vocabulary=replace(VOCABULARY, end_id=9))):
            with self.assertRaises(ValueError):
                pack_examples(EXAMPLES, vocabulary=VOCABULARY, policy=POLICY, artifact=bad)
        for invalid in (b"{}", b'{"schema":1,"schema":2}', b'NaN', b'\xff'):
            with self.assertRaises(ValueError):
                load_tokenizer_artifact(invalid, expected_sha256=sha256(invalid).hexdigest(), revision="fixture/v1")

    def test_total_content_limit_counts_original_not_only_retained_tokens(self):
        examples = tuple(ChatExample(str(index), (ChatMessage("assistant", (10,) * 256),)) for index in range(65))
        with self.assertRaisesRegex(ValueError, "16384"):
            pack_examples(examples, vocabulary=VOCABULARY, policy=POLICY)
        boundary = pack_examples(examples[:64], vocabulary=VOCABULARY, policy=POLICY)
        self.assertEqual(len(boundary.examples), 64)
        self.assertTrue(all(example.truncated for example in boundary.examples))


if __name__ == "__main__":
    unittest.main()
