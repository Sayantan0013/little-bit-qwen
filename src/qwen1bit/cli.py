"""Thin command line: load the runtime, generate once, print the text.

Stdout carries only the generated text so it pipes cleanly; timing and
throughput go to stderr. ``python -m qwen1bit`` runs :func:`main`.
"""
import argparse
import contextlib
import sys
from pathlib import Path
from typing import Sequence

from .runtime import DEFAULT_MODEL, QwenRuntime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen1bit",
        description="Greedy text generation from a LittleBit Qwen3 "
                    "checkpoint through the packed word_pair runtime.",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help="local checkpoint directory or Hugging Face model id "
             f"(default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--littlebit-repo", default="../LittleBit",
        help="path to a LittleBit checkout providing the quantization "
             "package (default: ../LittleBit)")
    parser.add_argument("--prompt", required=True,
                        help="prompt text to continue")
    parser.add_argument("--new-tokens", type=int, default=64,
                        help="maximum new tokens, including the token "
                             "selected from the prompt prefill (default: 64)")
    parser.add_argument("--eager", action="store_true",
                        help="decode eagerly instead of capturing a CUDA graph")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="sampling temperature; 0.0 (default) is greedy")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exit_exc:  # usage error or --help
        return int(exit_exc.code or 0)

    # LittleBit's loader prints INFO chatter; keep stdout to the text alone.
    with contextlib.redirect_stdout(sys.stderr):
        runtime = QwenRuntime.from_pretrained(
            model_path=args.model, littlebit_repo=Path(args.littlebit_repo))
        result = runtime.generate(args.prompt, max_new_tokens=args.new_tokens,
                                  use_graph=not args.eager,
                                  temperature=args.temperature)
    sys.stdout.write(result.text + "\n")
    sys.stdout.flush()
    # Throughput counts post-prefill decode steps only (the prefill-selected
    # first token cost no decode time); 0 steps -> rate is meaningless.
    n_decode = len(result.token_ids) - 1
    if n_decode > 0 and result.decode_seconds > 0:
        rate = f" ({n_decode / result.decode_seconds:.1f} tok/s)"
    else:
        rate = " (throughput unavailable: no decode steps)"
    print(f"decode {result.decode_seconds:.2f}s{rate}", file=sys.stderr)
    return 0
