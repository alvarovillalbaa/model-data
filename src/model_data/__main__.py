"""Pack or independently audit explicit pretokenized JSON inputs."""

import argparse
import json
from pathlib import Path
import sys

from . import ChatExample, ChatMessage, PackingPolicy, TokenVocabulary, audit_layout, load_tokenizer_artifact, pack_examples
from .contracts import MAX_JSON_BYTES, read_json


def _read(path, limit):
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError("input exceeds its byte limit")
    return data


def _json_line(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", choices=("pack", "audit"), default="pack")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New JSON output path; otherwise print JSON")
    parser.add_argument("--tokenizer-artifact", type=Path)
    parser.add_argument("--tokenizer-sha256")
    parser.add_argument("--tokenizer-revision")
    args = parser.parse_args(argv)
    try:
        data = read_json(_read(args.input, MAX_JSON_BYTES).decode("utf-8"))
        expected_keys = {"schema", "vocabulary", "policy", "examples"} | ({"layout"} if args.operation == "audit" else set())
        if type(data) is not dict or set(data) != expected_keys or data["schema"] != "chat-packing-input/v1":
            raise ValueError("input fields must match chat-packing-input/v1 and the requested operation")
        if type(data["vocabulary"]) is not dict or type(data["policy"]) is not dict or type(data["examples"]) is not list:
            raise ValueError("vocabulary/policy must be objects and examples must be an array")
        vocabulary, policy = TokenVocabulary(**data["vocabulary"]), PackingPolicy(**data["policy"])
        examples = []
        for example in data["examples"]:
            if type(example) is not dict or set(example) != {"example_id", "messages"} or type(example["messages"]) is not list:
                raise ValueError("example needs example_id and a messages array")
            messages = []
            for message in example["messages"]:
                if type(message) is not dict or set(message) != {"role", "tokens"} or type(message["tokens"]) is not list:
                    raise ValueError("message needs role and a token ID array")
                messages.append(ChatMessage(message["role"], tuple(message["tokens"])))
            examples.append(ChatExample(example["example_id"], tuple(messages)))
        options = (args.tokenizer_artifact, args.tokenizer_sha256, args.tokenizer_revision)
        if any(option is not None for option in options) and not all(option is not None for option in options):
            raise ValueError("tokenizer artifact, SHA-256 and revision must be supplied together")
        artifact = load_tokenizer_artifact(_read(args.tokenizer_artifact, 65536), expected_sha256=args.tokenizer_sha256,
                                           revision=args.tokenizer_revision) if args.tokenizer_artifact is not None else None
        layout = pack_examples(examples, vocabulary=vocabulary, policy=policy, artifact=artifact).to_dict() if args.operation == "pack" else data["layout"]
        audit = audit_layout(layout, examples, vocabulary=vocabulary, policy=policy, artifact=artifact)
        report = {"schema": "packing-check/v1", "layout": layout, "audit": audit.to_dict()}
        serialized = _json_line(report)
        if len(serialized.encode("utf-8")) > MAX_JSON_BYTES:
            raise ValueError("serialized packing report exceeds the JSON transport byte limit")
        if args.operation == "pack":
            audit_request = _json_line({**data, "layout": layout})
            if len(audit_request.encode("utf-8")) > MAX_JSON_BYTES:
                raise ValueError("prospective audit request exceeds the JSON transport byte limit")
        if args.output is None:
            print(serialized, end="")
        else:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(serialized)
        return 0 if audit.passed else 1
    except (OSError, ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
