"""Render, prefix-truncate and next-fit pack explicitly pretokenized examples."""

from dataclasses import dataclass

from .contracts import (
    ExampleSummary, IGNORE_TARGET, PackedBlock, PackedLayout, PackingPolicy,
    TokenOrigin, validate_inputs,
)


@dataclass(frozen=True)
class _Token:
    token_id: int
    origin: TokenOrigin
    eligible: bool


def _render(example, vocabulary, policy):
    tokens = []

    def append(token_id, kind, role=None, eligible=False):
        tokens.append(_Token(token_id, TokenOrigin(example.example_id, len(tokens), kind, role), eligible))

    role_ids = {"system": vocabulary.system_id, "user": vocabulary.user_id, "assistant": vocabulary.assistant_id}
    if policy.include_bos:
        append(vocabulary.bos_id, "bos")
    for message in example.messages:
        eligible = policy.supervision == "all_content" or message.role == "assistant"
        if policy.template == "delimited":
            append(vocabulary.start_id, "start", message.role)
        append(role_ids[message.role], "role", message.role)
        for token_id in message.tokens:
            append(token_id, "content", message.role, eligible)
        append(vocabulary.end_id, "end", message.role, eligible and policy.supervise_message_end)
    retained = tuple(tokens[:policy.max_example_tokens])
    summary = ExampleSummary(example.example_id, len(tokens), len(retained), len(retained) < len(tokens), len(tokens) - len(retained))
    return retained, summary


def _block(tokens, vocabulary, policy):
    pads = [_Token(vocabulary.pad_id, TokenOrigin(None, None, "padding", None), False)] * (policy.block_size - len(tokens))
    values = pads + tokens if policy.padding_side == "left" else tokens + pads
    origins = tuple(token.origin for token in values)
    targets = []
    for index, token in enumerate(values):
        target = IGNORE_TARGET
        if index + 1 < len(values):
            following = values[index + 1]
            if (token.origin.example_id is not None and following.origin.example_id == token.origin.example_id
                    and following.origin.local_position == token.origin.local_position + 1 and following.eligible):
                target = following.token_id
        targets.append(target)
    attention = tuple(tuple(
        query.example_id is not None and key.example_id == query.example_id
        and key.local_position <= query.local_position for key in origins
    ) for query in origins)
    return PackedBlock(tuple(token.token_id for token in values), origins,
                       tuple(origin.local_position if origin.local_position is not None else 0 for origin in origins),
                       tuple(targets), attention)


def pack_examples(examples, *, vocabulary, policy=PackingPolicy(), artifact=None):
    """Pack whole retained examples; immutable outputs contain no caller lists."""
    examples = validate_inputs(examples, vocabulary, policy, artifact)
    blocks, summaries, current = [], [], []
    for example in examples:
        tokens, summary = _render(example, vocabulary, policy)
        summaries.append(summary)
        if current and len(current) + len(tokens) > policy.block_size:
            blocks.append(_block(current, vocabulary, policy))
            current = []
        current.extend(tokens)
    if current:
        blocks.append(_block(current, vocabulary, policy))
    return PackedLayout(vocabulary, policy, artifact, tuple(summaries), tuple(blocks))
