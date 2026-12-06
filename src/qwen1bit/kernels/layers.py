"""RMSNorm, RoPE table lookup, and Triton LM-head support for decode.

Decode (M=1) uses the fused Triton paths into per-module static buffers.
Prefill keeps the Qwen3 reference RMSNorm math because its fp32 accumulation
differs slightly from the bf16-chain reference. RoPE cos/sin tables are built
once per model and shared by every rotary module.
"""
import types

import torch
import triton
import triton.language as tl


@triton.jit
def _lm_head_gemv_kernel(X, W, Y, VOCAB: tl.constexpr, HID: tl.constexpr,
                         BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr):
    """Y[v] = sum_k X[k]*W[v,k]; W bf16 (VOCAB, HID) read once, fp32 acc."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_V + tl.arange(0, BLOCK_V)
    vmask = rows < VOCAB
    acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
    for k in range(0, HID, BLOCK_K):
        cols = k + tl.arange(0, BLOCK_K)
        cmask = cols < HID
        xv = tl.load(X + cols, mask=cmask, other=0.0).to(tl.float32)
        wblk = tl.load(W + rows[:, None] * HID + cols[None, :],
                       mask=vmask[:, None] & cmask[None, :],
                       other=0.0).to(tl.float32)
        acc += tl.sum(wblk * xv[None, :], axis=1)
    tl.store(Y + rows, acc.to(tl.bfloat16), mask=vmask)


@triton.jit
def _rmsnorm_kernel(X, W, Y, N: tl.constexpr, EPS: tl.constexpr,
                    BLOCK: tl.constexpr):
    """Y[row] = X[row] * rsqrt(mean(X[row]^2) + eps) * W   (fp32 accumulation)."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = 0.0
    for start in range(0, N, BLOCK):
        cols = start + offs
        x = tl.load(X + row * N + cols, mask=cols < N, other=0.0).to(tl.float32)
        acc += tl.sum(x * x)
    rms = tl.math.rsqrt(acc / N + EPS)
    for start in range(0, N, BLOCK):
        cols = start + offs
        x = tl.load(X + row * N + cols, mask=cols < N, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
        tl.store(Y + row * N + cols, (x * rms * w).to(tl.bfloat16), mask=cols < N)


def rmsnorm_triton(x2d, weight, eps, out):
    """x2d: (rows, N) contiguous bf16; out: preallocated (rows, N)."""
    rows, n = x2d.shape
    _rmsnorm_kernel[(rows,)](x2d, weight, out, n, eps,
                             BLOCK=1024, num_warps=4)
    return out


def fast_lm_head_forward(module, x):
    """Instance-patched lm_head: Triton GEMV into a reused logits buffer."""
    W = module.weight.data
    VOCAB, HID = W.shape
    if not hasattr(module, "_logits_buf"):
        module._logits_buf = torch.empty(VOCAB, dtype=torch.bfloat16,
                                         device=x.device)
    _lm_head_gemv_kernel[(triton.cdiv(VOCAB, 64),)](
        x.reshape(-1), W, module._logits_buf, VOCAB, HID,
        BLOCK_V=64, BLOCK_K=512, num_warps=4)
    return module._logits_buf.reshape(1, 1, VOCAB)


def rope_table_forward(module, x, position_ids):
    pos = position_ids.reshape(-1)
    cos = module._cos_tab.index_select(0, pos).view(*position_ids.shape, -1)
    sin = module._sin_tab.index_select(0, pos).view(*position_ids.shape, -1)
    return cos, sin


def rmsnorm_forward(module, hidden_states):
    """Decode (1 token): Triton fused RMSNorm into a static buffer.
    Prefill: stock torch math (fp32 accumulate differs slightly from the
    bf16-chain stock math, so prefill keeps the reference path)."""
    if hidden_states.shape[-2] == 1 and hidden_states.is_cuda:
        if not hasattr(module, "_out_buf"):
            module._out_buf = torch.empty(1, 1, module.weight.shape[0],
                                          dtype=hidden_states.dtype,
                                          device=hidden_states.device)
        rmsnorm_triton(hidden_states.reshape(1, -1), module.weight.data,
                       module.variance_epsilon, module._out_buf)
        return module._out_buf
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    return Qwen3RMSNorm.forward(module, hidden_states)


def patch_decode_overheads(model, max_pos):
    """RoPE lookup tables (shared, one copy) + fast lm_head. Call AFTER the
    model is on its final device."""
    table_cos = table_sin = None
    for mod in model.modules():
        if type(mod).__name__ == "Qwen3RotaryEmbedding":
            if table_cos is None:
                inv = mod.inv_freq.float()
                pos = torch.arange(max_pos, device=inv.device, dtype=torch.float32)
                freqs = pos[:, None] * inv[None, :]
                emb = torch.cat((freqs, freqs), dim=-1) * mod.attention_scaling
                table_cos = emb.cos().to(torch.bfloat16)
                table_sin = emb.sin().to(torch.bfloat16)
            mod._cos_tab = table_cos
            mod._sin_tab = table_sin
            mod.forward = types.MethodType(rope_table_forward, mod)
    lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if lm_head is None and hasattr(model, "lm_head"):
        lm_head = model.lm_head
    if lm_head is not None:
        lm_head.forward = types.MethodType(fast_lm_head_forward, lm_head)
    for mod in model.modules():
        if type(mod).__name__ == "Qwen3RMSNorm":
            mod.forward = types.MethodType(rmsnorm_forward, mod)
