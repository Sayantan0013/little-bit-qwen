"""M=1 grouped-query decode attention.

The online-softmax kernel is used only for the decode shape the runtime
needs: one query token on CUDA with an additive mask over the full static KV
cache, converting the boolean keep-mask Transformers 5.x supplies. Every other
shape, dtype, or device delegates to the Qwen3 eager attention reference with
a causal mask when Transformers omits it.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _gqa_decode_kernel(Q, K, V, MASK, O, scale, KH_STRIDE,
                       GH: tl.constexpr, HD: tl.constexpr, MAXL: tl.constexpr,
                       BLOCK_L: tl.constexpr):
    """M=1 GQA decode attention, one program per q head, online softmax.
    Reads the FULL StaticCache K/V (beyond-L entries masked via additive mask)."""
    pid = tl.program_id(0)
    g = pid // GH
    offs_d = tl.arange(0, HD)
    q = tl.load(Q + pid * HD + offs_d).to(tl.float32)
    m_i = tl.full((1,), float("-inf"), tl.float32)
    l_i = tl.zeros((1,), dtype=tl.float32)
    acc = tl.zeros((HD,), dtype=tl.float32)
    for start in range(0, MAXL, BLOCK_L):
        js = start + tl.arange(0, BLOCK_L)
        jmask = js < MAXL
        kblk = tl.load(K + g * KH_STRIDE + js[:, None] * HD + offs_d[None, :],
                       mask=jmask[:, None], other=0.0).to(tl.float32)
        msk = tl.load(MASK + js, mask=jmask, other=0.0).to(tl.float32)
        sc = tl.sum(kblk * q[None, :], axis=1) * scale + msk
        sc = tl.where(jmask, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=0))
        p = tl.exp(sc - m_new)
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        vblk = tl.load(V + g * KH_STRIDE + js[:, None] * HD + offs_d[None, :],
                       mask=jmask[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * vblk, axis=0)
        m_i = m_new
    tl.store(O + pid * HD + offs_d, (acc / l_i).to(tl.bfloat16))


class _BufHolder:
    pass


_DEFAULT_MODULE = _BufHolder()


def _additive_mask(attention_mask, dtype):
    """Transformers 5.x SDPA supplies a bool keep-mask, but the kernel and
    the eager reference add the mask, so False becomes the dtype minimum."""
    if attention_mask is None or attention_mask.dtype != torch.bool:
        return attention_mask
    additive = torch.zeros_like(attention_mask, dtype=dtype)
    additive.masked_fill_(~attention_mask, torch.finfo(dtype).min)
    return additive


def _causal_mask(query, key, position_ids):
    """Additive causal mask in the eager reference's 0/min convention.
    position_ids hold the true query positions (an empty StaticCache prefill
    leaves future slots in the cache, a chunk after a past prefix starts
    later); without them the last query is aligned with the last key."""
    q_len, k_len = query.shape[2], key.shape[2]
    if position_ids is None or position_ids.shape[-1] != q_len:
        start = max(k_len - q_len, 0)
        position_ids = torch.arange(start, start + q_len, device=query.device)
    position_ids = position_ids.to(device=query.device, dtype=torch.long)
    if position_ids.ndim == 1:
        position_ids = position_ids.unsqueeze(0)
    keys = torch.arange(k_len, device=query.device)
    allowed = keys.view(1, 1, 1, k_len) <= position_ids[:, None, :, None]
    mask = torch.zeros(allowed.shape, dtype=query.dtype, device=query.device)
    return mask.masked_fill_(~allowed, torch.finfo(query.dtype).min)


def qwen_attention(module, query, key, value, attention_mask=None,
                   scaling=None, dropout=0.0, **kwargs):
    """Dispatcher registered over 'sdpa' in ALL_ATTENTION_FUNCTIONS.
    q_len==1 (decode): custom M=1 GQA kernel. Else: stock eager attention."""
    if module is None:
        module = _DEFAULT_MODULE
    attention_mask = _additive_mask(attention_mask, query.dtype)
    if attention_mask is None and query.shape[2] > 1:
        # Transformers 5.x relies on SDPA's is_causal and omits the mask for
        # unpadded prefill; eager attention is only causal through a mask.
        attention_mask = _causal_mask(query, key, kwargs.get("position_ids"))
    if query.shape[2] != 1 or not query.is_cuda or attention_mask is None:
        from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
        return eager_attention_forward(module, query, key, value, attention_mask,
                                       scaling=scaling, dropout=dropout, **kwargs)
    q = query.reshape(query.shape[1], -1)
    n_heads, HD = q.shape
    kv_heads = key.shape[1]
    gh = n_heads // kv_heads
    if not hasattr(module, "_attn_out"):
        module._attn_out = torch.empty(n_heads * HD, dtype=query.dtype,
                                       device=query.device)
    _gqa_decode_kernel[(n_heads,)](
        q, key, value, attention_mask, module._attn_out,
        scaling if scaling is not None else HD ** -0.5,
        key.stride(1), GH=gh, HD=HD, MAXL=attention_mask.shape[-1],
        BLOCK_L=64, num_warps=4)
    return module._attn_out.view(1, n_heads, 1, HD), None


def patch_attention():
    """Route sdpa calls through the M=1 decode kernel (config stays 'sdpa' so
    HF's mask building is unchanged)."""
    import transformers.modeling_utils as mu
    mu.ALL_ATTENTION_FUNCTIONS["sdpa"] = qwen_attention
