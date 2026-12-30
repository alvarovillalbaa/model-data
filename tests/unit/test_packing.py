"""T2: authored pretokenized chat fixtures and exact hand-derived masks."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, asdict, replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from model_data import ChatExample, ChatMessage, IGNORE_TARGET, PackingPolicy, TokenVocabulary, audit_layout, load_tokenizer_artifact, pack_examples
from model_data.__main__ import main


VOCABULARY = TokenVocabulary(32, 1, 2, 3, 4, 0, 5, 6)
EXAMPLES = (
    ChatExample("a", (ChatMessage("user", (10, 11)), ChatMessage("assistant", (12,)))),
    ChatExample("b", (ChatMessage("assistant", (13, 14)),)),
)


def policy(**changes):
    return PackingPolicy(**{"block_size": 16, "max_example_tokens": 16, "include_bos": True,
                            "supervise_message_end": True, **changes})


class PackingTests(unittest.TestCase):
    def test_role_template_hand_tokens_targets_and_origin_positions(self):
        layout = pack_examples(EXAMPLES, vocabulary=VOCABULARY, policy=policy())
        block = layout.blocks[0]
        self.assertEqual(block.token_ids, (6, 2, 10, 11, 4, 3, 12, 4, 6, 3, 13, 14, 4, 0, 0, 0))
        targets = [IGNORE_TARGET] * 16
        for index, token in ((5, 12), (6, 4), (9, 13), (10, 14), (11, 4)):
            targets[index] = token
        self.assertEqual(block.targets, tuple(targets))
        self.assertEqual(block.position_ids, tuple(range(8)) + tuple(range(5)) + (0, 0, 0))
        self.assertEqual(block.origins[5].kind, "role")
        self.assertEqual(block.origins[6].role, "assistant")
        self.assertEqual(block.origins[8].example_id, "b")
        self.assertEqual(block.origins[8].local_position, 0)
        self.assertTrue(audit_layout(layout, EXAMPLES, vocabulary=VOCABULARY, policy=policy()).passed)

    def test_loss_queries_are_shifted_from_supervised_token_positions(self):
        examples = (ChatExample("single", (ChatMessage("assistant", (12,)),)),)
        block = pack_examples(examples, vocabulary=VOCABULARY, policy=policy(block_size=4, max_example_tokens=4)).blocks[0]
        self.assertEqual(block.token_ids, (6, 3, 12, 4))
        self.assertEqual(block.targets, (-100, 12, 4, -100))
        self.assertEqual(block.loss_mask, (False, True, True, False))
        self.assertEqual(block.origins[1].kind, "role")  # Unsupplied control still predicts answer.

    def test_prompt_is_attention_context_despite_no_prompt_supervision(self):
        block = pack_examples(EXAMPLES, vocabulary=VOCABULARY, policy=policy()).blocks[0]
        self.assertEqual(block.targets[1:4], (-100, -100, -100))
        self.assertEqual(block.attention_mask[6], (True,) * 7 + (False,) * 9)
        self.assertFalse(any(block.attention_mask[8][:8]))
        self.assertEqual(block.attention_mask[8][8:], (True,) + (False,) * 7)

    def test_delimited_template_and_all_content_end_policy(self):
        layout = pack_examples(EXAMPLES, vocabulary=VOCABULARY,
                               policy=policy(template="delimited", supervision="all_content"))
        block = layout.blocks[0]
        self.assertEqual(block.token_ids, (6, 5, 2, 10, 11, 4, 5, 3, 12, 4, 6, 5, 3, 13, 14, 4))
        self.assertEqual(block.targets[2:5], (10, 11, 4))
        self.assertEqual(block.targets[5:8], (-100, -100, 12))
        self.assertEqual(block.targets[-1], -100)
        self.assertTrue(audit_layout(layout, EXAMPLES, vocabulary=VOCABULARY,
                                     policy=policy(template="delimited", supervision="all_content")).passed)

    def test_left_padding_resets_real_positions_and_has_no_visibility_or_targets(self):
        chosen = policy(block_size=20, max_example_tokens=20, padding_side="left")
        block = pack_examples(EXAMPLES, vocabulary=VOCABULARY, policy=chosen).blocks[0]
        self.assertEqual(block.token_ids[:7], (0,) * 7)
        self.assertEqual(block.position_ids[:7], (0,) * 7)
        self.assertEqual(block.targets[:7], (-100,) * 7)
        for index in range(7):
            self.assertFalse(any(block.attention_mask[index]))
            self.assertFalse(any(row[index] for row in block.attention_mask))
        self.assertEqual(block.position_ids[7:], tuple(range(8)) + tuple(range(5)))
        self.assertTrue(audit_layout(pack_examples(EXAMPLES, vocabulary=VOCABULARY, policy=chosen),
                                     EXAMPLES, vocabulary=VOCABULARY, policy=chosen).passed)

    def test_padding_id_equal_to_end_preserves_real_end_supervision(self):
        vocabulary = replace(VOCABULARY, pad_id=4)
        block = pack_examples(EXAMPLES, vocabulary=vocabulary, policy=policy()).blocks[0]
        self.assertEqual(block.token_ids[7], block.token_ids[13])
        self.assertEqual(block.origins[7].kind, "end")
        self.assertEqual(block.origins[13].kind, "padding")
        self.assertTrue(block.attention_mask[7][7])
        self.assertFalse(any(block.attention_mask[13]))
        self.assertEqual(block.targets[6], 4)
        self.assertEqual(block.targets[13], -100)

    def test_prefix_truncation_never_invents_end_or_future_target(self):
        chosen = policy(block_size=10, max_example_tokens=7)
        layout = pack_examples(EXAMPLES[:1], vocabulary=VOCABULARY, policy=chosen)
        self.assertEqual(layout.blocks[0].token_ids[:7], (6, 2, 10, 11, 4, 3, 12))
        self.assertEqual(layout.blocks[0].targets[5:8], (12, -100, -100))
        self.assertEqual(asdict(layout.examples[0]), {"example_id": "a", "original_length": 8,
                                                    "retained_length": 7, "truncated": True, "dropped_tokens": 1})
        self.assertTrue(audit_layout(layout, EXAMPLES[:1], vocabulary=VOCABULARY, policy=chosen).passed)

    def test_next_fit_keeps_examples_whole_and_in_source_order(self):
        examples = tuple(ChatExample(str(index), (ChatMessage("assistant", (10,) * length),))
                         for index, length in enumerate((4, 3, 2)))
        chosen = policy(block_size=10, max_example_tokens=10, include_bos=False)
        layout = pack_examples(examples, vocabulary=VOCABULARY, policy=chosen)
        self.assertEqual(len(layout.blocks), 2)
        self.assertEqual([origin.example_id for origin in layout.blocks[0].origins], ["0"] * 6 + [None] * 4)
        self.assertEqual([origin.example_id for origin in layout.blocks[1].origins], ["1"] * 5 + ["2"] * 4 + [None])
        self.assertEqual(layout.blocks[1].targets[4], -100)
        self.assertTrue(audit_layout(layout, examples, vocabulary=VOCABULARY, policy=chosen).passed)

    def test_all_declared_policy_axes_and_tokenizer_optional_operation(self):
        for template in ("role", "delimited"):
            for padding in ("left", "right"):
                for supervision in ("assistant_content", "all_content"):
                    for end in (False, True):
                        chosen = policy(template=template, padding_side=padding, supervision=supervision,
                                        supervise_message_end=end, max_example_tokens=7)
                        layout = pack_examples(EXAMPLES, vocabulary=VOCABULARY, policy=chosen)
                        self.assertIsNone(layout.to_dict()["tokenizer"])
                        self.assertTrue(audit_layout(layout.to_dict(), EXAMPLES, vocabulary=VOCABULARY, policy=chosen).passed)

    def test_explicit_artifact_hash_revision_and_mapping_are_retained(self):
        raw = (Path(__file__).resolve().parents[2] / "examples/token-vocabulary.json").read_bytes()
        artifact = load_tokenizer_artifact(raw, expected_sha256=sha256(raw).hexdigest(), revision="authored/v1")
        layout = pack_examples(EXAMPLES, vocabulary=VOCABULARY, policy=policy(), artifact=artifact)
        self.assertEqual(layout.to_dict()["tokenizer"], {"sha256": sha256(raw).hexdigest(), "revision": "authored/v1"})
        self.assertTrue(audit_layout(layout, EXAMPLES, vocabulary=VOCABULARY, policy=policy(), artifact=artifact).passed)

    def test_empty_content_and_zero_target_cases_remain_explicit(self):
        examples = (ChatExample("empty", (ChatMessage("assistant", ()),)),)
        without_end = pack_examples(examples, vocabulary=VOCABULARY, policy=policy(supervise_message_end=False))
        self.assertFalse(any(without_end.blocks[0].loss_mask))
        with_end = pack_examples(examples, vocabulary=VOCABULARY, policy=policy())
        self.assertEqual(with_end.blocks[0].targets[1], 4)
        truncated = pack_examples(EXAMPLES, vocabulary=VOCABULARY, policy=policy(max_example_tokens=1))
        self.assertFalse(any(truncated.blocks[0].loss_mask))
        self.assertTrue(audit_layout(truncated, EXAMPLES, vocabulary=VOCABULARY, policy=policy(max_example_tokens=1)).passed)

    def test_output_is_deeply_immutable_and_serialized_copies_are_independent(self):
        examples = list(EXAMPLES)
        layout = pack_examples(examples, vocabulary=VOCABULARY, policy=policy())
        examples.reverse()
        with self.assertRaises(FrozenInstanceError):
            layout.blocks[0].targets = ()
        with self.assertRaises(FrozenInstanceError):
            layout.blocks[0].origins[0].example_id = "changed"
        wire = layout.to_dict()
        wire["blocks"][0]["token_ids"][0] = 31
        self.assertEqual(layout.blocks[0].token_ids[0], 6)

    def test_auditor_never_calls_packer_or_render_helper(self):
        layout = pack_examples(EXAMPLES, vocabulary=VOCABULARY, policy=policy())
        with patch("model_data.packing.pack_examples", side_effect=AssertionError("packer called")), \
             patch("model_data.packing._render", side_effect=AssertionError("renderer called")):
            self.assertTrue(audit_layout(layout, EXAMPLES, vocabulary=VOCABULARY, policy=policy()).passed)

    def test_cli_pack_audit_rejection_and_no_overwrite(self):
        fixture = json.loads((Path(__file__).resolve().parents[2] / "examples/chat-packing.json").read_text())
        with tempfile.TemporaryDirectory(prefix="packing-cli-") as directory:
            root = Path(directory)
            source, output = root / "input.json", root / "packed.json"
            source.write_text(json.dumps(fixture))
            self.assertEqual(main(["--input", str(source), "--output", str(output)]), 0)
            original = output.read_bytes()
            with redirect_stderr(StringIO()):
                self.assertEqual(main(["--input", str(source), "--output", str(output)]), 2)
            self.assertEqual(output.read_bytes(), original)
            layout = json.loads(original)["layout"]
            layout["blocks"][0]["targets"][0] = 10
            fixture["layout"] = layout
            source.write_text(json.dumps(fixture))
            captured = StringIO()
            with redirect_stdout(captured):
                self.assertEqual(main(["--operation", "audit", "--input", str(source)]), 1)
            self.assertFalse(json.loads(captured.getvalue())["audit"]["passed"])

    def _cli_resource_fixture(self):
        fixture = json.loads((Path(__file__).resolve().parents[2] / "examples/chat-packing.json").read_text())
        examples = tuple(ChatExample(row["example_id"], tuple(ChatMessage(message["role"], tuple(message["tokens"]))
                                                             for message in row["messages"])) for row in fixture["examples"])
        vocabulary = TokenVocabulary(**fixture["vocabulary"])
        chosen = PackingPolicy(**fixture["policy"])
        layout = pack_examples(examples, vocabulary=vocabulary, policy=chosen).to_dict()
        audit = audit_layout(layout, examples, vocabulary=vocabulary, policy=chosen).to_dict()
        encode = lambda value: (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode()
        return encode(fixture), encode({"schema": "packing-check/v1", "layout": layout, "audit": audit}), encode({**fixture, "layout": layout})

    def test_cli_report_overflow_rejects_before_output_or_overwrite(self):
        source_bytes, report_bytes, _ = self._cli_resource_fixture()
        cap = len(source_bytes) + 1
        self.assertLess(cap, len(report_bytes))
        with tempfile.TemporaryDirectory(prefix="packing-report-cap-") as directory:
            source, output = Path(directory) / "input.json", Path(directory) / "report.json"
            source.write_bytes(source_bytes)
            for existing in (False, True):
                if existing:
                    output.write_bytes(b"existing report\n")
                stdout, stderr = StringIO(), StringIO()
                with patch("model_data.__main__.MAX_JSON_BYTES", cap), redirect_stdout(stdout), redirect_stderr(stderr):
                    self.assertEqual(main(["--input", str(source), "--output", str(output)]), 2)
                self.assertIn("serialized packing report", stderr.getvalue())
                self.assertEqual(stdout.getvalue(), "")
                self.assertEqual(output.exists(), existing)
                if existing:
                    self.assertEqual(output.read_bytes(), b"existing report\n")

    def test_cli_prospective_audit_request_must_fit_even_when_report_fits(self):
        source_bytes, report_bytes, audit_bytes = self._cli_resource_fixture()
        cap = len(report_bytes)
        self.assertLessEqual(len(source_bytes), cap)
        self.assertLess(cap, len(audit_bytes))
        with tempfile.TemporaryDirectory(prefix="packing-audit-cap-") as directory:
            source, output = Path(directory) / "input.json", Path(directory) / "report.json"
            source.write_bytes(source_bytes)
            for existing in (False, True):
                if existing:
                    output.write_bytes(b"existing report\n")
                stdout, stderr = StringIO(), StringIO()
                with patch("model_data.__main__.MAX_JSON_BYTES", cap), redirect_stdout(stdout), redirect_stderr(stderr):
                    self.assertEqual(main(["--input", str(source), "--output", str(output)]), 2)
                self.assertIn("prospective audit request", stderr.getvalue())
                self.assertEqual(stdout.getvalue(), "")
                self.assertEqual(output.exists(), existing)
                if existing:
                    self.assertEqual(output.read_bytes(), b"existing report\n")


if __name__ == "__main__":
    unittest.main()
