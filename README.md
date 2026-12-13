# qwen1bit — Qwen3 LittleBit `word_pair` inference runtime

Greedy text generation from a [LittleBit](https://github.com/SamsungLabs/LittleBit)
Qwen3 checkpoint through one maintained Triton decode path: resident packed
int32 sign words, the fused `word_pair` GEMV at M=1, fused RMSNorm/RoPE/GQA
decode kernels, a Triton LM-head GEMV, and a whole-step CUDA graph. Extracted
from the Micella `m28_packed_gemv` `word_pair` milestone; `word_pair_decode`
is installed directly as the packed decode implementation.

## Reused environment (no new dependencies)

Everything runs on the already-working Micella virtualenv on an RTX 4050
Laptop (6 GB). Do not install anything into it; no dependency beyond the
existing Torch/Triton/Transformers/LittleBit stack is required.

- Interpreter: `../micella/.venv/bin/python` (Python 3.12.11, Torch 2.14.1+cu130,
  Triton 3.8.0, Transformers 5.19.0)
- LittleBit checkout: `../LittleBit` (provides the `quantization` package)
- Default checkpoint: `LittleBitLLM/littlebit-qwen3-8b-0.55bpw` (Hugging Face
  Hub id or a local directory containing the same files)

On another machine, `requirements.txt` pins exactly this verified stack.

`../LittleBit` is passed explicitly before its import (no hard-coded search,
no modification of the checkout). Both `../micella` and `../LittleBit` are
read-only for this project.

## CLI

```bash
PYTHONPATH=src ../micella/.venv/bin/python -m qwen1bit \
  --prompt "Give one short reason why the sky is blue." --new-tokens 24
```

Options: `--model` (checkpoint id/path), `--littlebit-repo` (default
`../LittleBit`; use an absolute path when running from a directory at another
depth, e.g. a git worktree), required `--prompt`, `--new-tokens` (default 64,
counts the token selected from the prompt prefill; generation stops earlier
on EOS), `--eager` (skip CUDA-graph capture), `--temperature` (default 0.0
= greedy; > 0 samples from `softmax(logits / T)` — set
`torch.manual_seed(...)` in library use if you want reproducible draws;
the CLI run itself is unseeded).

Stdout contains only the generated text so it pipes cleanly; LittleBit loader
chatter and the decode diagnostic go to stderr. Measured on the RTX 4050 with
a warm Triton cache (real output of the second identical run):

```console
$ PYTHONPATH=src ../micella/.venv/bin/python -m qwen1bit \
    --prompt "Give one short reason why the sky is blue." --new-tokens 24
 The sky is blue because it is the same color as the moon. The moon is blue because it is the same color
decode 0.64s (36.0 tok/s)
```

(The two console lines above are stdout + the final stderr line of one
measured run; LittleBit loader INFO chatter is elided. Run from the project
root, where the default `--littlebit-repo ../LittleBit` resolves; from
another directory, pass an absolute path.)

The tok/s figure is post-prefill decode steps divided by `decode_seconds`
(23 decode steps in 0.64 s here); the first token comes from prefill and
costs no decode time. When a run needed zero decode steps the diagnostic
says `throughput unavailable` instead. The first run after a cold Triton
cache pays kernel compilation inside `decode_seconds`, so warm-cache numbers
are the representative ones. The text is what greedy decoding from
a 0.55-bpw base (non-instruct) checkpoint produces; the point is the
mechanics and determinism, not the factuality.

## Library API

```python
from pathlib import Path
from qwen1bit import QwenRuntime

rt = QwenRuntime.from_pretrained(          # packs on CPU, then moves to CUDA
    "LittleBitLLM/littlebit-qwen3-8b-0.55bpw",
    littlebit_repo=Path("../LittleBit"), device="cuda")
r = rt.generate("Some prompt:", max_new_tokens=64, use_graph=True)
r = rt.generate("Some prompt:", max_new_tokens=64, temperature=0.8)
                     # temperature=0.0 (default) is greedy argmax; > 0
                     # samples from softmax(logits / T), drawn eagerly
                     # outside the CUDA graph so replay stays valid
print(r.text)          # decoding of the generated tokens only
r.token_ids            # every generated token, including the prefill-selected
                       # first token and graph warm-up tokens
r.decode_seconds       # post-prefill decode wall time (warm eager steps,
                       # graph capture, replays; excludes prompt prefill)
```

`max_new_tokens` includes the first token (selected from the last prompt
position with `logits_to_keep=1`); non-positive limits are rejected; EOS stops
early and EOS itself is returned but never re-forwarded. Each call builds a
fresh `StaticCache` sized `prompt_len + max_new_tokens + 8`, so eager and
graph runs are position-aligned by construction and a loaded runtime can
serve repeated prompts.

## Tests

Unit suite (no checkpoint needed; integration tests self-skip):

```bash
rm -rf .triton-cache && TRITON_CACHE_DIR="$PWD/.triton-cache" \
  PYTHONPATH=src ../micella/.venv/bin/python -m unittest discover -s tests -t .
```

Clearing the Triton cache before numerical runs follows Micella's documented
cache-poisoning history.

Real-checkpoint acceptance gate (opt-in; loads the 8B checkpoint once per
process, weights are fetched from the Hub if not cached):

```bash
rm -rf .triton-cache && TRITON_CACHE_DIR="$PWD/.triton-cache" \
  PYTHONPATH=src \
  QWEN1BIT_TEST_MODEL=LittleBitLLM/littlebit-qwen3-8b-0.55bpw \
  QWEN1BIT_TEST_LITTLEBIT_REPO=/absolute/path/to/LittleBit \
  ../micella/.venv/bin/python -m unittest -v tests.test_runtime_integration
```

Gate contents: exact eager≡graph token-ID agreement for one prompt,
requests of 1 and 3 tokens (no longer than the warm-up), and repeated graph
generation over different prompts.

## Prefill/decode timing expectations

- `decode_seconds` excludes prompt prefill and includes graph warm-up,
  capture, and replays.
- The first decode on a cold Triton cache also pays kernel compilation: the
  same CLI call measured `decode 10.51s` cold versus `0.72–1.92s` warm on the
  RTX 4050. Judge speed from a warm-cache run; first-run numbers are not a
  runtime characteristic.
- Model load (CPU pack + CUDA transfer of ~3 GB of factors) takes ~40 s.

## Provenance and license

Kernel and generation work is extracted from Micella (`m28_packed_gemv`,
`m25b_graph`, `fast_model`) with the LittleBit loader from `../LittleBit`;
neither source repository is modified by this package. LittleBit is licensed
CC BY-NC 4.0, and the `littlebit-qwen3-8b-0.55bpw` checkpoint is released
under CC BY-NC 4.0 (base model Qwen/Qwen3-8B). That is non-commercial use
only; check both licenses before redistributing anything derived from them.
