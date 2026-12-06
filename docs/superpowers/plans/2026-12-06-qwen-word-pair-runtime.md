# Qwen `word_pair` Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reusable Python/Triton Qwen3 LittleBit generation runtime whose M=1 packed projections use Micella's final `word_pair` kernel and whose eager and CUDA-graph runs preserve the complete greedy token stream.

**Architecture:** A `src/qwen1bit` package owns sign packing, Triton kernels, optimized LittleBit modules, and generation. Hugging Face still owns Qwen and the sibling LittleBit repository still loads checkpoints; prefill uses eager unpacked matrix math while decode uses static packed buffers, with optional whole-step graph capture.

**Tech Stack:** Python 3.12, PyTorch 2.14.1+cu130, Triton 3.8.0, Transformers 5.19.0, LittleBit, standard-library `unittest`, setuptools.

**Spec:** `docs/superpowers/specs/2026-12-06-qwen-word-pair-runtime-design.md`

## Global Constraints

- Do not edit `../micella` or `../LittleBit`; run commands from `/home/neo/Projects/qwen-1-bit` or its approved worktree. In that worktree, use absolute paths for the external Python environment and LittleBit checkout.
- Use `word_pair` for every residual packed LittleBit projection at M=1, single-pair word GEMV for non-residual modules, and eager matrix multiplication for prefill.
- Pack on CPU before moving the model to CUDA. Factors must be exactly ±1, packed LSB-first into `int32` rows with zero/+1 padding.
- Do not port old candidates, int8/FP8 alternatives, post-training tools, native code, or persistent unpacked factor storage.
- Reuse `../micella/.venv/bin/python`; do not install dependencies unless a selected validation command reports one missing. Tests use `unittest`, not pytest.
- Use the literal package layout `src/qwen1bit`; run ordinary tests with `PYTHONPATH=src ../micella/.venv/bin/python -m unittest discover -s tests -t . -v`.
- Default model: `LittleBitLLM/littlebit-qwen3-8b-0.55bpw`. Keep shape-fallback configs but do not require other checkpoints.
- Preserve Micella's BF16 accumulation/output behavior and normalized maximum relative-error tolerance of `2e-2` for packed comparisons.
- Retain cache tails and position alignment as correctness requirements; a speedup never excuses wrong or dropped tokens.
- Never publish Micella's old benchmark throughput as an expected result for this runtime.

## Review Focus

- Empty prompts, zero/negative row lengths, non-binary tensors, and wrong packed shapes should fail with clear exceptions before model mutation; Tasks 1, 4, and 5 own the respective tests.
- Non-multiple-of-32 projection dimensions and attention cache lengths past a full block must not read padding or adjacent memory; Tasks 2 and 3 pin these with numerical comparisons.
- `max_new_tokens` below the three-step graph warm-up, EOS during warm-up, and repeated calls must return all and only valid tokens; Task 5 tests eager edge cases and real graph integration.
- Fast LM-head must receive final-prompt-position inputs, not a flattened prompt; Task 5 asserts `logits_to_keep=1` and checks graph/eager identity.
- Process-wide attention patches and lazy static buffers must not leak into unrelated tests or mutate packed weights/render stale outputs; Tasks 3 and 4 include restoration and repeated-call assertions.

---

### Task 1: Package Skeleton and Exact Sign Packing

**Files:**
- Create: `pyproject.toml`, `src/qwen1bit/__init__.py`, `src/qwen1bit/packing.py`, `tests/__init__.py`, `tests/test_packing.py`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: only Torch.
- Produces: `pack_signs(t: torch.Tensor) -> torch.Tensor` and `unpack_signs(packed: torch.Tensor, cols: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor`; later tasks use these for all V/U factors.
- `pack_signs` accepts a two-dimensional ±1 tensor and returns contiguous `(rows, ceil(cols/32))` `int32`, without using 32-bit accumulation overflow.
- `unpack_signs` restores `(rows, cols)` values in the requested dtype and rejects negative `cols` or an incompatible second packed dimension.

- [ ] **Step 1: Create package metadata and the failing packing tests**

Set setuptools package discovery to `src`, require `torch>=2.6`, `triton>=3.2`, and `transformers>=4.51`, and define console script `qwen1bit = qwen1bit.cli:main`. Ignore `.venv/`, `.triton-cache/`, Python caches, and build outputs. In `tests/test_packing.py`, cover known bit order, parameterized round trips at columns `0, 1, 31, 32, 33`, and validation before implementation exists:

```python
first = torch.ones(1, 32, dtype=torch.int8)
first[0, 0] = -1
self.assertEqual(pack_signs(first).item(), 1)
self.assertEqual(pack_signs(-torch.ones(1, 32, dtype=torch.int8)).item(), -1)
for cols in (0, 1, 31, 32, 33):
    signs = torch.randint(0, 2, (2, cols), dtype=torch.int8) * 2 - 1
    packed = pack_signs(signs)
    self.assertEqual(packed.shape, (2, (cols + 31) // 32))
    self.assertTrue(torch.equal(unpack_signs(packed, cols, torch.int8), signs))
for bad in (torch.zeros(1, 2), torch.full((1, 2), 2), torch.ones(1, 1, 1)):
    with self.assertRaises(ValueError): pack_signs(bad)
with self.assertRaises(ValueError): unpack_signs(torch.zeros(1, 1, dtype=torch.int32), -1)
with self.assertRaises(ValueError): unpack_signs(torch.zeros(1, 2, dtype=torch.int32), 32)
```

- [ ] **Step 2: Run the tests and confirm the red failure**

Run: `PYTHONPATH=src ../micella/.venv/bin/python -m unittest tests.test_packing -v`
Expected: FAIL because `qwen1bit.packing` does not exist.

- [ ] **Step 3: Implement packing and unpacking**

Extract Micella's int64 LSB-first packing arithmetic and bit-position unpack logic. Validate rank and exact ±1 values before conversion to int8; zero-column rows produce zero packed words. Keep helpers pure and do not import either source repository.

- [ ] **Step 4: Verify packing**

Run: `PYTHONPATH=src ../micella/.venv/bin/python -m unittest tests.test_packing -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit the independent utility**

The controller provisioned the feature worktree and already committed the design/plan. Do not initialize another repository or alter branch state; commit only this task's package and test changes:

```bash
git add .gitignore pyproject.toml docs src tests
git commit -m "feat: add runtime packing foundation"
```

### Task 2: Port the `word_pair` Decode Kernels

**Files:**
- Create: `src/qwen1bit/kernels/__init__.py`, `src/qwen1bit/kernels/packed.py`, `tests/test_packed.py`

**Interfaces:**
- Consumes: `qwen1bit.packing.pack_signs` and module attributes established by Micella: `_fcols`, `out_features`, `residual`, `V_bits`, `U_bits`, `v2`, `v1`, `u2`, `u1`, `_s_vu`, `_h`, `_y`, optional `_R` variants and `_yR`, and `bias`.
- Produces: `word_decode(module, xf: torch.Tensor) -> torch.Tensor` and `word_pair_decode(module, xf: torch.Tensor) -> torch.Tensor`; `word_pair_decode` dispatches to `word_decode` when `residual` is false and otherwise leaves two cached H buffers on the module. Task 4 installs `word_pair_decode` directly.
- Preserve all `_TUNED` entries and `_DEFAULT_CFG`; unknown shapes use the fallback.

- [ ] **Step 1: Write failing fake-module numerical tests**

Use small CUDA modules built with `SimpleNamespace` and random BF16 scales. Test residual/non-residual, bias/no-bias, shape `(in=70, rank=35, out=47)`, and real ranks `208, 544, 824`. Compute expected H and Y with unpacked factors and the LittleBit equations, then assert:

```python
actual = word_pair_decode(module, x)
error = (actual.float() - expected.float()).abs().max() / expected.float().abs().max().clamp_min(1e-6)
self.assertLess(error.item(), 2e-2)
before = {name: tensor.clone() for name, tensor in packed_tensors(module).items()}
word_pair_decode(module, x.clone())
for name, tensor in packed_tensors(module).items():
    self.assertTrue(torch.equal(tensor, before[name]))
```

Skip the class when CUDA is unavailable. Include separate test methods for residual fused epilogue, non-residual fallback, real ranks, and repeated-call weight immutability/output correctness.

- [ ] **Step 2: Run the failing kernel tests**

Run: `PYTHONPATH=src ../micella/.venv/bin/python -m unittest tests.test_packed -v`
Expected: FAIL because the packed kernel module is absent.

- [ ] **Step 3: Extract only the final kernel path**

Port `_word_gemv`, `_word_pair_v`, `_word_pair_u`, launch helpers, `_h2`, `word_decode`, and `word_pair_decode` from `m28_packed_gemv.py`. Do not import benchmark code, baseline packed kernels, candidate registries, measurement controllers, or tokenizer/model loading. Retain masks on both rows and packed words, V prescale, paired U output addition, and final-only bias.

- [ ] **Step 4: Verify kernels and numerical tails**

Clear only this project's ignored Triton cache before this run, then run:

```bash
rm -rf .triton-cache
TRITON_CACHE_DIR="$PWD/.triton-cache" PYTHONPATH=src ../micella/.venv/bin/python -m unittest tests.test_packed -v
```

Expected: all tests PASS with no mismatch above `2e-2`. If there is a compile error or numerical mismatch, debug the ported code rather than loosening the tolerance.

- [ ] **Step 5: Commit the final packed path**

```bash
git add src/qwen1bit/kernels tests/test_packed.py
git commit -m "feat: port fused word-pair GEMV"
```

### Task 3: Extract Attention and Decode Support Kernels

**Files:**
- Create: `src/qwen1bit/kernels/attention.py`, `src/qwen1bit/kernels/layers.py`, `tests/test_attention.py`, `tests/test_layers.py`

**Interfaces:**
- Produces `qwen_attention(module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kwargs)`, `patch_attention() -> None`, `rmsnorm_triton(x2d, weight, eps, out) -> torch.Tensor`, `rope_table_forward(module, x, position_ids)`, `fast_lm_head_forward(module, x)`, and `patch_decode_overheads(model, max_pos: int) -> None`.
- `qwen_attention` uses the online-softmax GQA kernel only for CUDA q_len=1 with a mask and otherwise calls Qwen3 eager attention. `patch_attention` installs that dispatcher at `ALL_ATTENTION_FUNCTIONS['sdpa']`.
- Layer patches use shared BF16 RoPE tables and per-module static decode outputs; prefill RMSNorm remains Qwen3 reference math.

- [ ] **Step 1: Write failing attention and layer tests**

Port the GQA comparisons for `(MAXL, L)` pairs `(256,1), (256,17), (256,64), (256,255), (110,100), (32,8), (32,31), (100,99)` and assert maximum absolute error below `0.02` against SDPA with GQA. Save the original `sdpa` registry function before `patch_attention()` and restore it in `addCleanup`.

For layers, compare M=1 RMSNorm and LM-head against float-converted Torch references at a hidden length of `1030`, verify RoPE indices are not all position zero for `[0, 7]`, and check an M=1 output's shape/dtype. Include two consecutive kernel calls with different valid inputs so static-buffer reuse cannot return the first result.

- [ ] **Step 2: Run the failing support-kernel tests**

Run: `PYTHONPATH=src ../micella/.venv/bin/python -m unittest tests.test_attention tests.test_layers -v`
Expected: FAIL because `attention.py` and `layers.py` are absent.

- [ ] **Step 3: Port only the necessary support code**

Move the masked-tail GQA kernel and dispatcher, RMSNorm Triton wrapper, RoPE lookup and table construction, fast LM-head, and model patches. Remove `MICELLA_NORM`, int8/factored imports, hard-coded repository paths, and printed milestone messages. Rename Micella-facing symbols consistently to Qwen names without changing numerical code.

- [ ] **Step 4: Verify support kernels and registry cleanup**

Run: `rm -rf .triton-cache && TRITON_CACHE_DIR="$PWD/.triton-cache" PYTHONPATH=src ../micella/.venv/bin/python -m unittest tests.test_attention tests.test_layers -v`
Expected: all tests PASS, including non-block-multiple cache tests; `ALL_ATTENTION_FUNCTIONS['sdpa']` is restored after the test.

- [ ] **Step 5: Commit support kernels**

```bash
git add src/qwen1bit/kernels tests/test_attention.py tests/test_layers.py
git commit -m "feat: add Qwen decode support kernels"
```

### Task 4: Replace LittleBit Modules with Packed Modules Atomically

**Files:**
- Create: `src/qwen1bit/packed_model.py`, `tests/helpers.py`, `tests/test_packed_model.py`
- Modify: `src/qwen1bit/kernels/layers.py` only if model integration exposes a directly related patch defect.

**Interfaces:**
- Consumes: Tasks 1–3 and `quantization.modules.littlebit.LittleBitLinear` after the caller has supplied the LittleBit import root.
- Produces: `pack_model(model: torch.nn.Module) -> tuple[int, int]`, returning `(n_tensors_packed, bytes_saved)`; and `patch_model(model: torch.nn.Module) -> None`, applying `patch_decode_overheads` at `model.config.max_position_embeddings` and `patch_attention`.
- Packing and prefill logic live in `packed_model.py`; this module must not import any Micella benchmark.

- [ ] **Step 1: Create the real LittleBit fixture and failing model tests**

Adapt only Micella's `make_mod` construction into `make_linear(out_features=95, in_features=70, split=64, bias=True, residual=True)`. Use `nn.Linear` → `LittleBitLinear.__quant_convert__` → real BF16 state loading; import `quantization` after adding the sibling LittleBit path and completing its known util-first initialization. Allow tests to shorten main/residual V/U dimensions to rank 35 while keeping actual tensor shapes authoritative.

Test these behaviors:

```python
source = make_linear()
reference = copy.deepcopy(source).eval()
packed = make_linear().eval()
n_tensors, saved = pack_model(packed)
self.assertEqual((n_tensors, saved > 0), (4, True))
self.assertEqual(pack_model(packed), (0, 0))
self.assertFalse(any(k.endswith('_bits') for k in torch.nn.Module.state_dict(packed)))
```

Assert prefill matches the unmodified reference and M=1 matches within `2e-2` for residual and non-residual with/without bias. Build a sequential model whose second module contains a non-binary V and assert `pack_model` raises while neither module's class or factor attributes have changed. Run one packed module twice with different inputs and assert the second output matches its own reference, not the first.

- [ ] **Step 2: Run the model-conversion tests red**

Run: `PYTHONPATH=src ../micella/.venv/bin/python -m unittest tests.test_packed_model -v`
Expected: FAIL because `packed_model.py` is absent.

- [ ] **Step 3: Implement conversion and the packed module class**

Prevalidate every factor in the whole model before mutating any module. Register nonpersistent packed and small static buffers, delete unpacked factors only after CPU packing, precompute main/residual scales, and assign `word_pair_decode` as `_packed_decode`. Port the source prefill unpacking equations, including `torch.compile(dynamic=False)` with eager fallback, M=1 shape restoration, and bias behavior. Call `pack_model` before `.to('cuda')` in future loading. Expose `patch_model` as the single composition of support patches.

- [ ] **Step 4: Run component verification**

Run: `rm -rf .triton-cache && TRITON_CACHE_DIR="$PWD/.triton-cache" PYTHONPATH=src ../micella/.venv/bin/python -m unittest tests.test_packed tests.test_packed_model -v`
Expected: all packed kernel and real LittleBit conversion tests PASS; invalid conversion is atomic and state dicts contain no packed buffers.

- [ ] **Step 5: Commit model integration**

```bash
git add src/qwen1bit/packed_model.py tests
git commit -m "feat: integrate packed LittleBit modules"
```

### Task 5: Build Correct Eager and CUDA-Graph Generation

**Files:**
- Create: `src/qwen1bit/runtime.py`, `tests/test_runtime.py`, `tests/test_runtime_integration.py`

**Interfaces:**
- Produces frozen dataclass `GenerationResult(text: str, token_ids: tuple[int, ...], decode_seconds: float)` and class `QwenRuntime`.
- `QwenRuntime(model, tokenizer)` accepts an already loaded model for testing; `QwenRuntime.from_pretrained(model_path=DEFAULT_MODEL, littlebit_repo=Path('../LittleBit'), device='cuda') -> QwenRuntime` loads tokenizer/model, packs before CUDA transfer, calls `patch_model`, and sets eval/cache mode.
- `QwenRuntime.generate(prompt: str, max_new_tokens: int = 64, use_graph: bool = True) -> GenerationResult` supplies Task 6's only generation API. Generated text excludes the input prompt and uses normal tokenizer decoding.

- [ ] **Step 1: Write failing eager-generation contract tests**

Create a tiny fake model/tokenizer that records input IDs, positions, cache arguments, and `logits_to_keep`; its logits emit a fixed ID sequence and EOS. Use a fake cache and avoid real CUDA for these tests. Cover:

```python
result = runtime.generate('ab', max_new_tokens=2, use_graph=False)
self.assertEqual(result.token_ids, expected_ids[:2])
self.assertEqual(result.text, decoded_expected_text)
self.assertTrue(all(call['logits_to_keep'] == 1 for call in model.prefill_calls))
self.assertEqual(model.decode_positions, [prompt_length])
```

Add tests for EOS before the limit, one-token requests, repeated generation using fresh caches/independent outputs, empty prompts and non-positive lengths raising `ValueError`, and `use_graph=True` on a CPU-only fake model raising a clear CUDA requirement error before capture.

- [ ] **Step 2: Run generation-contract tests red**

Run: `PYTHONPATH=src ../micella/.venv/bin/python -m unittest tests.test_runtime -v`
Expected: FAIL because `runtime.py` is absent.

- [ ] **Step 3: Implement model loading and eager generation**

Resolve `littlebit_repo`, reject a missing directory with a useful error, insert it for LittleBit imports, and load via `LittleBitModel.from_pretrained(..., torch_dtype=torch.bfloat16, device='cpu')`. Move the already packed model to the requested CUDA device, install support patches, and call eval. Resolve the model device for token creation and support int/list EOS IDs.

For generation, reject empty prompts and non-positive limits; require a positive tokenized prompt. Create `StaticCache(max_batch_size=1, max_cache_len=prompt_length + max_new_tokens + 8)`, prefill at positions `0..n-1` with `logits_to_keep=1`, and take exactly the last-position argmax as token zero. Decode additional tokens at `n, n+1, ...`, stopping on EOS without forwarding EOS again. Synchronize around total post-prefill wall timing.

- [ ] **Step 4: Implement graph continuation without losing warm tokens**

Reuse static token/position buffers and the Micella whole-model graph step. Run at most three genuine eager decode steps, append their IDs, and stop immediately on EOS or limit. If tokens remain, capture one `forward_only` step (no fills within capture) and replay until finished. Include eager warm steps, capture, and replays in `decode_seconds`; never use benchmark-only return slicing.

- [ ] **Step 5: Verify eager contract and add opt-in real graph tests**

Run: `PYTHONPATH=src ../micella/.venv/bin/python -m unittest tests.test_runtime -v`
Expected: all eager contract tests PASS.

Create integration tests skipped unless both CUDA and `QWEN1BIT_TEST_MODEL` are present. Load once; for the same 24-token prompt request compare `generate(..., use_graph=False).token_ids` exactly with `generate(..., use_graph=True).token_ids` using the same cache length. Also test graph requests of 1 and 3 tokens, EOS/limit bounds, and two consecutive graph runs with different prompts to catch stale buffers or cache reuse.

- [ ] **Step 6: Commit generation before the slower integration run**

```bash
git add src/qwen1bit/runtime.py tests/test_runtime.py tests/test_runtime_integration.py
git commit -m "feat: add eager and graphed Qwen generation"
```

### Task 6: Add the CLI, Documentation, and Full Acceptance Run

**Files:**
- Create: `src/qwen1bit/cli.py`, `src/qwen1bit/__main__.py`, `README.md`, `tests/test_cli.py`
- Modify: `src/qwen1bit/__init__.py`, `docs/superpowers/specs/2026-12-06-qwen-word-pair-runtime-design.md` only to record verified implementation details or limitations.

**Interfaces:**
- Consumes: `QwenRuntime` and `GenerationResult` exactly as Task 5 defines.
- Produces `main(argv: Sequence[str] | None = None) -> int` and `python -m qwen1bit`; parser options are `--model`, `--littlebit-repo`, required `--prompt`, `--new-tokens` (default 64), and `--eager`.

- [ ] **Step 1: Write failing CLI tests**

Patch `QwenRuntime.from_pretrained` and use a fake result to assert defaults, path/prompt/limit/eager forwarding, generated text on stdout, diagnostic throughput on stderr, and that invalid `max_new_tokens` errors are not hidden by broad exception handling.

- [ ] **Step 2: Run the red CLI test**

Run: `PYTHONPATH=src ../micella/.venv/bin/python -m unittest tests.test_cli -v`
Expected: FAIL because CLI entry points are absent.

- [ ] **Step 3: Implement CLI and usage documentation**

Keep stdout clean for generated text; print decode wall time and tokens/second to stderr. Compute throughput from post-prefill decode steps (`len(token_ids) - 1`), not from the prefill-selected first token, and report throughput as unavailable when no decode step was needed. README documents the reused environment, LittleBit path, minimal CLI, library API, test commands, real integration gate, prefill/decode expectations, and Micella/LittleBit attribution and checkpoint license restrictions. Export `QwenRuntime` and `GenerationResult`; no model load at import time.

- [ ] **Step 4: Run all ordinary verification**

Run: `rm -rf .triton-cache && TRITON_CACHE_DIR="$PWD/.triton-cache" PYTHONPATH=src ../micella/.venv/bin/python -m unittest discover -s tests -t . -v`
Expected: all component tests PASS, integration skipped unless the model variable is set, and no new dependencies requested.

- [ ] **Step 5: Run real-checkpoint eager/graph and CLI gates**

Use the local checkpoint path in `QWEN1BIT_TEST_MODEL` if available, otherwise the specified default Hub ID and allow normal Hugging Face download:

```bash
QWEN1BIT_TEST_MODEL=LittleBitLLM/littlebit-qwen3-8b-0.55bpw PYTHONPATH=src ../micella/.venv/bin/python -m unittest tests.test_runtime_integration -v
PYTHONPATH=src ../micella/.venv/bin/python -m qwen1bit --littlebit-repo ../LittleBit --prompt "Write a short paragraph about the sea:" --new-tokens 24
```

Expected: exact eager/graph token agreement; 1/3-token and repeated-call controls PASS; CLI prints 24 or fewer nonempty tokens with EOS/limit respected. Record actual device/time in the final report, without claiming prior benchmark numbers.

- [ ] **Step 6: Review and commit the complete runtime**

Run `git --no-pager diff --check` and inspect `git status --short` plus `git --no-pager diff` for debug code, unrelated files, or changes outside this repository. Commit documentation and CLI:

```bash
git add README.md pyproject.toml src tests docs
git commit -m "feat: ship Qwen word-pair inference runtime"
```
