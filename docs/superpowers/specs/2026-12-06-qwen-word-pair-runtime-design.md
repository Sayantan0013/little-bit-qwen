# Qwen `word_pair` runtime design

## Intent

Turn Micella's selected `m28_packed_gemv` `word_pair` experiment into a small,
usable Qwen inference runtime in this currently empty project. Generate text
from a LittleBit Qwen3 checkpoint through one maintained decode path, rather
than copying the milestone scripts and installing candidate methods temporarily.

The reason for this extraction is to preserve the measured kernel work while
removing benchmark-only dispatch, hard-coded imports, and generation code whose
return value intentionally omits warm-up tokens.

## Scope chosen with the user

Use Python, CUDA/Triton, Hugging Face Transformers, and the existing LittleBit
loader. This is not a native-runtime rewrite and does not remove the LittleBit
dependency.

Target `LittleBitLLM/littlebit-qwen3-8b-0.55bpw` by default. Other LittleBit
Qwen3 checkpoints may work through the shape fallback but are not an acceptance
target.

## Goals

- Provide a reusable runtime object that loads once and can generate greedily
  from multiple prompts.
- Offer a command-line entry point for model path, LittleBit repository path,
  prompt, maximum new tokens, and eager versus CUDA-graph execution.
- Use `word_pair` for every residual packed LittleBit projection at M=1.
  Retain the corresponding single-pair word GEMV for non-residual modules and
  eager matrix multiplication for prefill.
- Extract the supporting packed loader, fused RMSNorm, M=1 GQA attention,
  RoPE tables, Triton LM-head, and graph-safe static-cache generation needed
  for an end-to-end runtime.
- Leave numerical and byte-level checks for packed signs, odd dimensions,
  bias/residual epilogues, cache tails, and position-aligned generation.
- Document setup and verification using the already working
  `../micella/.venv/bin/python` environment.

## Non-goals and anti-goals

- No Rust/CUDA rewrite, server, interactive UI, batching, sampling,
  speculative decoding, quantized KV cache, or new model architectures.
- No old `word`, `packed2`, tiled, tensor-core, int8, or FP8 alternative paths;
  no candidate-selection controller or milestone result files.
- No post-training, calibration, checkpoint-compression, or perplexity tools.
- No persistent unpacked factor copies and no repacked checkpoint format.
- Do not copy Micella wholesale: only runtime dependencies and focused tests
  come across. Do not edit `../micella` or `../LittleBit`.
- A fast kernel that changes generation because of cache-position, masking,
  dropped warm-up-token, or stale-buffer bugs is a failure, not an optimization.

## Approaches considered

1. **Clean Hugging Face + Triton runtime — selected.** Keep the tested model
   implementation and LittleBit checkpoint loader, but own kernels and
   generation in normal package modules. This has the least new model code and
   the clearest numerical reference. The user selected this approach.
2. **Self-contained Python model implementation — rejected.** It would remove
   `../LittleBit`, but duplicating Qwen and LittleBit loading/decoding is
   substantial unrelated work and creates another implementation to validate.
3. **Native Rust/CUDA engine — rejected for this change.** Micella lists this
   as a possible destination after kernels settle. Rewriting the now-final
   Triton path and model runtime together would obscure correctness and delay
   a usable result.

## Source extraction

- `benchmarks/m28_packed_gemv.py`: `_word_gemv`, `_word_pair_v`,
  `_word_pair_u`, tuned launch configurations, static buffers, and decode
  formulas. `word_pair_decode` is installed directly as the packed decode
  implementation, not through a candidate context manager.
- `kernels/fast_model.py`: CPU-before-GPU sign packing, `_FastLittleBitLinear`
  prefill behavior, precomputed scales and static buffers, RoPE tables,
  RMSNorm dispatch, GQA dispatcher, and Triton LM-head.
- `kernels/factored_gemm.py`: only `rmsnorm_triton` and its one required
  Triton kernel. The old factored GEMV candidates are not imported.
- `benchmarks/m25b_graph.py`: the corrected prompt-prefill/cache-position
  sequence and whole-step CUDA graph, adapted to return every generated token.
- `kernels/test_gqa_decode.py` and packed-component checks: focused numerical
  coverage, not historical benchmark plumbing.

Micella validates exactly +-1 factors before mutation and packs each row into
LSB-first `int32` words. It stores original column counts separately because
the final word can contain padding. Main and residual scales remain distinct;
U folds bias and residual addition into the epilogue. The sign bit XOR applies
+1 for zero and -1 for one after the V input scale. Accumulation and output
rounding retain the source behavior.

## Package structure

Use a `src/` package layout throughout.

- `src/qwen1bit/kernels/packed.py`: word and word-pair Triton kernels and launches.
- `src/qwen1bit/kernels/attention.py`: graph-safe M=1 GQA online-softmax kernel.
- `src/qwen1bit/kernels/layers.py`: RMSNorm, RoPE table lookup, and LM-head support.
- `src/qwen1bit/packed_model.py`: packing, optimized LittleBitLinear subclass, and
  one-time patches to the loaded model.
- `src/qwen1bit/runtime.py`: tokenizer/model ownership, prompt prefill, eager and
  graph generation, EOS handling, and generation results.
- `src/qwen1bit/cli.py` and `__main__.py`: thin argument parsing and text output.
- `tests/`: pure packing tests, CUDA kernel tests, and opt-in real-checkpoint
  integration checks.
- `pyproject.toml` and `README.md`: package metadata, dependencies, and exact
  commands. No new runtime dependency beyond the existing Torch, Triton,
  Transformers, and LittleBit stack.

Use **qwen1bit** for imports. The CLI can be invoked without installation as
`PYTHONPATH=src ../micella/.venv/bin/python -m qwen1bit ...`.

## Loading and dependency setup

The loader calls `LittleBitModel.from_pretrained` on CPU with BF16 factors,
validates and packs all supported linear factors on CPU, prepares static
buffers, and only then moves the model to CUDA. It enables the fast norm,
RoPE, attention, and LM-head paths after that transfer.

The import root for `quantization` is an explicit runtime constructor/CLI
argument (`--littlebit-repo`), defaulting to the sibling `../LittleBit` for
this workspace. Resolve it before importing LittleBit. Do not retain either
of Micella's conflicting hard-coded Windows and Linux paths. No hidden global
search or automatic modification of the external repository.

Keep Micella's known-working SDPAttention registry adapter, including eager
attention for prefill. This is process-wide Transformers configuration, as in
the source project; the CLI is single-model. Tests save and restore shared
registries. The unused `MICELLA_NORM` switch is removed: fused norm is part of
the selected runtime.

## Generation contract

`QwenRuntime.generate(prompt, max_new_tokens, use_graph=True)` returns the
full generated text, ordered token IDs, and total post-prefill decode wall time
for the requested run. `max_new_tokens` includes the first token selected from
prefill logits. Reject non-positive lengths. Stop before the requested limit
on EOS, and preserve normal Transformers tokenizer behavior.

Each call creates its own StaticCache sized for that prompt and remaining
steps. Prefill writes positions `0..prompt_length-1` and explicitly passes
`logits_to_keep=1`; its last-position logits select the first generated token.
This also guarantees that the M=1 Triton LM-head never receives the whole
flattened prompt. Decode starts at position `prompt_length`. Never forward
position zero a second time.

For graph execution, up to three ordinary eager steps warm Triton and populate
real KV slots. These steps are genuine generated tokens and therefore appear
in the returned sequence. Capture only if tokens remain, with static token
and position buffers outside the graph and no resetting fills inside it.
Replay produces the remaining tokens. Small requests work without special
return-slicing rules. Timing includes eager warm steps, graph capture, and
replays, excluding prompt prefill; document that first-run compilation and
capture are included rather than publishing Micella's tuned throughput as an
expected runtime result.

## Verification and acceptance

Run with the existing Micella virtualenv on the RTX 4050; the system Python
has no Torch/Triton/Transformers installations. Do not reinstall dependencies
unless the selected checks show an actual missing dependency.

1. CPU round-trip and bit-order tests cover zero/negative column tails and
   reject non-binary factors.
2. CUDA packed-kernel tests compare BF16 outputs against the direct unpacked
   LittleBit equations for residual and non-residual modules, with and without
   bias. Include non-word-multiple ranks, padded rows, and repeated calls to
   prove packed weights are not mutated.
3. GQA tests retain cache-length and valid-length combinations not divisible
   by the attention block size.
4. Component smoke tests exercise prefill versus M=1 dispatch without a large
   checkpoint.
5. An opt-in real-checkpoint test, enabled by `QWEN1BIT_TEST_MODEL`, loads the
   runtime once and compares all token IDs from position-aligned eager and
   graph generation for the same prompt. Also exercise a request no longer
   than the warm-up sequence and repeated generation on the same object.
6. Run the CLI once on the real checkpoint and verify nonempty coherent text,
   correct EOS/limit behavior, and no mutation of either source repository.

Before kernel testing, clear the relevant Triton cache if touching cached
kernel definitions, then run numerical checks; Micella documents prior silent
cache-poisoning failures. A performance comparison is secondary to exact
position-aligned eager/graph token agreement.

## Builder decisions

The builder may choose internal helper names and test fixtures, use the same
numerical tolerances justified by Micella's BF16 checks, and keep public API
surface minimal. No new configuration modes or speculative abstraction are
needed. Any required Transformers compatibility adjustment must preserve the
existing Micella environment as the reference implementation.

## Verified implementation details (acceptance, 2026-12-06)

- `LittleBitModel.from_pretrained` excludes `lm_head` from quantization
  (`quant_util.apply_littlebit_patch` passes `exclude_names=["lm_head"]`), so
  on the real checkpoint `model.lm_head` is a plain `torch.nn.Linear` with a
  real BF16 `weight`. `pack_model` therefore leaves it unpacked and the
  Triton LM-head GEMV (which reads `module.weight`) handles it directly; no
  special-casing is needed.
- LittleBit's loader prints `INFO:` lines to stdout; the CLI redirects stdout
  to stderr around loading/generation so stdout carries only the generated
  text.
- First decode after a cold Triton cache includes kernel compilation and is
  compile-dominated (measured `decode 10.51s` vs `0.72-1.92s` warm for 24
  tokens on the RTX 4050); the README documents warm-cache timing as the
  representative figure.
