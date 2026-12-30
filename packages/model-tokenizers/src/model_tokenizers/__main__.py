"""Train or compare bounded byte-pair artifacts and inspect explicit vocabulary backends."""

import argparse
from pathlib import Path
import sys

from . import compare, load_artifact, train
from .byte_bpe import _MAX_BYTES, _canonical, _read_json
from . import utf16


def _read(path, limit):
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"input exceeds {limit} bytes")
    return raw


def _load(path, digest, backend="byte-bpe/v1"):
    loader = utf16.load_artifact if backend == "utf16-escaped/v1" else load_artifact
    return loader(_read(path, _MAX_BYTES), expected_sha256=digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    operations.add_parser("fixed-utf16", help="emit the fixed 65,536-entry vocabulary artifact")
    fitting = operations.add_parser("train")
    fitting.add_argument("corpus", type=Path)
    fitting.add_argument("--max-merges", required=True, type=int)
    for name in ("inspect", "project"):
        operation = operations.add_parser(name)
        operation.add_argument("artifact", type=Path)
        operation.add_argument("--sha256", required=True)
        operation.add_argument("--backend", choices=("byte-bpe/v1", "utf16-escaped/v1"), default="byte-bpe/v1")
    comparison = operations.add_parser("compare")
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("--baseline-sha256", required=True)
    comparison.add_argument("--candidate-sha256", required=True)
    comparison.add_argument("--slices", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.operation == "fixed-utf16":
            output = utf16.UTF16Tokenizer().artifact_bytes()
        elif args.operation == "train":
            texts = _read_json(_read(args.corpus, 1024 * 1024))
            output = train(texts, max_merges=args.max_merges).artifact_bytes()
        elif args.operation == "compare":
            baseline = _load(args.baseline, args.baseline_sha256)
            candidate = _load(args.candidate, args.candidate_sha256)
            slices = _read_json(_read(args.slices, 2 * 1024 * 1024))
            output = _canonical(compare(baseline, candidate, slices))
        else:
            artifact = _load(args.artifact, args.sha256, args.backend)
            output = _canonical(artifact.inspect()) if args.operation == "inspect" else artifact.vocabulary_bytes()
    except (OSError, ValueError) as exc:
        print(f"model-tokenizers: {exc}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
