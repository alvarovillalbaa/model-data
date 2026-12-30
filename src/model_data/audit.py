"""Independent layout audit from original messages and declared token semantics.

This module never imports the packer or calls its rendering/block helpers. It
reconstructs a reference stream and checks every field with strict JSON types.
"""

from dataclasses import asdict

from .contracts import AuditReport, IGNORE_TARGET, PackedLayout, PackingPolicy, validate_inputs


def _same(actual, expected):
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return set(actual) == set(expected) and all(_same(actual[key], value) for key, value in expected.items())
    if type(expected) is list:
        return len(actual) == len(expected) and all(_same(a, b) for a, b in zip(actual, expected))
    return actual == expected


def _reference(examples, vocabulary, policy):
    streams, summaries = [], []
    role_ids = (vocabulary.system_id, vocabulary.user_id, vocabulary.assistant_id)
    for example in examples:
        stream, count = [], 0

        def emit(token_id, kind, role=None, eligible=False):
            nonlocal count
            if count < policy.max_example_tokens:
                stream.append((token_id, example.example_id, count, kind, role, eligible))
            count += 1

        if policy.include_bos:
            emit(vocabulary.bos_id, "bos")
        for message in example.messages:
            role_index = ("system", "user", "assistant").index(message.role)
            should_learn = policy.supervision == "all_content" or role_index == 2
            if policy.template != "role":
                emit(vocabulary.start_id, "start", message.role)
            emit(role_ids[role_index], "role", message.role)
            for content_id in message.tokens:
                emit(content_id, "content", message.role, should_learn)
            emit(vocabulary.end_id, "end", message.role, should_learn and policy.supervise_message_end)
        streams.append(stream)
        summaries.append({"example_id": example.example_id, "original_length": count,
                          "retained_length": len(stream), "truncated": count != len(stream),
                          "dropped_tokens": count - len(stream)})
    # A separate next-fit reference groups whole example streams, never fragments.
    groups = [[]]
    for stream in streams:
        used = sum(len(sequence) for sequence in groups[-1])
        if used + len(stream) > policy.block_size:
            groups.append([])
        groups[-1].append(stream)
    blocks = []
    for group in groups:
        real = [token for sequence in group for token in sequence]
        padding = [(vocabulary.pad_id, None, None, "padding", None, False)] * (policy.block_size - len(real))
        rows = (padding + real) if policy.padding_side == "left" else (real + padding)
        targets, visibility = [], []
        for q, query in enumerate(rows):
            target = IGNORE_TARGET
            if q + 1 < len(rows):
                following = rows[q + 1]
                if (query[3] != "padding" and following[1] == query[1]
                        and following[2] == query[2] + 1 and following[5]):
                    target = following[0]
            targets.append(target)
            visibility.append([query[3] != "padding" and key[3] != "padding"
                               and query[1] == key[1] and key[2] <= query[2] for key in rows])
        blocks.append({"token_ids": [row[0] for row in rows],
                       "origins": [{"example_id": row[1], "local_position": row[2], "kind": row[3], "role": row[4]} for row in rows],
                       "position_ids": [0 if row[3] == "padding" else row[2] for row in rows],
                       "targets": targets, "attention_mask": visibility})
    return {"schema": "packed-chat/v1", "vocabulary": asdict(vocabulary), "policy": asdict(policy),
            "examples": summaries, "blocks": blocks}


def audit_layout(layout, examples, *, vocabulary, policy=PackingPolicy(), artifact=None):
    """Check a native layout or candidate JSON object against independent inputs.

    Bad source declarations raise ValueError; a malformed/manipulated candidate
    returns passed=False. checked_tokens counts inspected slots including pads.
    """
    examples = validate_inputs(examples, vocabulary, policy, artifact)
    expected = _reference(examples, vocabulary, policy)
    expected["tokenizer"] = artifact.to_dict() if artifact is not None else None
    try:
        candidate = layout.to_dict() if type(layout) is PackedLayout else layout
    except (TypeError, ValueError, AttributeError):
        return AuditReport(False, ("malformed native layout",), 0, 0)
    if type(candidate) is not dict or set(candidate) != set(expected):
        return AuditReport(False, ("layout fields do not match packed-chat/v1",), 0, 0)
    violations = []
    for field in ("schema", "vocabulary", "policy", "tokenizer", "examples"):
        if not _same(candidate[field], expected[field]):
            violations.append(field + " mismatch")
    blocks = candidate["blocks"]
    if type(blocks) is not list or not 1 <= len(blocks) <= 128:
        return AuditReport(False, tuple(violations + ["blocks must be a list of 1..128 blocks"]), 0, 0)
    if len(blocks) != len(expected["blocks"]):
        violations.append("block count/next-fit coverage mismatch")
    checked_blocks = checked_tokens = 0
    for index, (block, reference) in enumerate(zip(blocks, expected["blocks"])):
        checked_blocks += 1
        if type(block) is not dict or set(block) != set(reference):
            violations.append(f"block {index} fields mismatch")
            continue
        checked_tokens += policy.block_size
        for field in reference:
            if not _same(block[field], reference[field]):
                violations.append(f"block {index} {field} mismatch")
    return AuditReport(not violations, tuple(violations), checked_blocks, checked_tokens)
