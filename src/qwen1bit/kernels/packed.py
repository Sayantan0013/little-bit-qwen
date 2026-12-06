"""Packed-word GEMV kernels for the M=1 LittleBit decode path.

Ported from Micella's final ``m28_packed_gemv`` ``word``/``word_pair``
candidates:

* one packed-word load per (row, word). The 32 bit positions are unrolled
  statically into elementwise accumulates of a [BLOCK_OUT, BLOCK_W] fp32
  tile, so a word-block pays one cross-lane reduction at the end.
* the sign is applied by XOR-ing the input's float sign bit instead of
  building ``1 - 2*bit`` and multiplying.
* the residual pair is fused: one V kernel writes h and h_R from a shared
  x, and one U kernel consumes both, folding the main output into the
  residual epilogue.
* bias is folded into the U epilogue instead of a separate elementwise add.
* launch configs are per shape; unknown shapes fall back to ``_DEFAULT_CFG``.

Everything reads the resident ``*_bits`` int32 buffers: no repacking and no
persistent unpack.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _word_gemv(X, INPUT_SCALE, W, SCALE, Y, RES, BIAS,
               COLS: tl.constexpr, OUT: tl.constexpr, WPR: tl.constexpr,
               PRESCALE: tl.constexpr, RESIDUAL: tl.constexpr,
               HAS_BIAS: tl.constexpr, BLOCK_OUT: tl.constexpr,
               BLOCK_W: tl.constexpr):
    """Y[o] = (sum_c X[c]*W[o,c]) * SCALE[o] (+ RES[o]) (+ BIAS[o]).

    W is 1-bit row-packed (LSB-first). One load per packed word; the 32 bit
    positions are unrolled into a [BLOCK_OUT, BLOCK_W] fp32 accumulator.
    """
    rows = tl.program_id(0) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    row_ok = rows < OUT
    wid = tl.arange(0, BLOCK_W)
    acc = tl.zeros((BLOCK_OUT, BLOCK_W), dtype=tl.float32)
    for w0 in range(0, WPR, BLOCK_W):
        words = w0 + wid
        wok = words < WPR
        packed = tl.load(W + rows[:, None] * WPR + words[None, :],
                         mask=row_ok[:, None] & wok[None, :], other=0)
        for b in tl.static_range(32):
            cols = words * 32 + b
            cok = cols < COLS
            xb = tl.load(X + cols, mask=cok, other=0.0).to(tl.float32)
            if PRESCALE:
                xb *= tl.load(INPUT_SCALE + cols, mask=cok,
                              other=0.0).to(tl.float32)
            bits = (packed >> b) & 1
            signed = (xb.to(tl.int32, bitcast=True)[None, :]
                      ^ (bits << 31)).to(tl.float32, bitcast=True)
            acc += signed
    value = tl.sum(acc, axis=1)
    value *= tl.load(SCALE + rows, mask=row_ok, other=0.0).to(tl.float32)
    if RESIDUAL:
        value += tl.load(RES + rows, mask=row_ok, other=0.0).to(tl.float32)
    if HAS_BIAS:
        value += tl.load(BIAS + rows, mask=row_ok, other=0.0).to(tl.float32)
    tl.store(Y + rows, value, mask=row_ok)


@triton.jit
def _word_pair_v(X, INPUT_SCALE, INPUT_SCALE_R, W, W_R, SCALE, SCALE_R,
                 H, H_R, COLS: tl.constexpr, OUT: tl.constexpr,
                 WPR: tl.constexpr, PRESCALE: tl.constexpr,
                 BLOCK_OUT: tl.constexpr, BLOCK_W: tl.constexpr):
    """Main and residual V projections from one shared x.

    H[o]   = sum_c X[c]*INPUT_SCALE[c]*W[o,c]   * SCALE[o]
    H_R[o] = sum_c X[c]*INPUT_SCALE_R[c]*W_R[o,c] * SCALE_R[o]
    """
    rows = tl.program_id(0) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    row_ok = rows < OUT
    wid = tl.arange(0, BLOCK_W)
    acc = tl.zeros((BLOCK_OUT, BLOCK_W), dtype=tl.float32)
    acc_r = tl.zeros((BLOCK_OUT, BLOCK_W), dtype=tl.float32)
    for w0 in range(0, WPR, BLOCK_W):
        words = w0 + wid
        wok = words < WPR
        wmask = row_ok[:, None] & wok[None, :]
        packed = tl.load(W + rows[:, None] * WPR + words[None, :],
                         mask=wmask, other=0)
        packed_r = tl.load(W_R + rows[:, None] * WPR + words[None, :],
                           mask=wmask, other=0)
        for b in tl.static_range(32):
            cols = words * 32 + b
            cok = cols < COLS
            xb = tl.load(X + cols, mask=cok, other=0.0).to(tl.float32)
            if PRESCALE:
                xbi = (xb * tl.load(INPUT_SCALE + cols, mask=cok,
                                    other=0.0).to(tl.float32)).to(
                                        tl.int32, bitcast=True)[None, :]
                xbi_r = (xb * tl.load(INPUT_SCALE_R + cols, mask=cok,
                                      other=0.0).to(tl.float32)).to(
                                          tl.int32, bitcast=True)[None, :]
            else:
                xbi = xb.to(tl.int32, bitcast=True)[None, :]
                xbi_r = xbi
            acc += (xbi ^ (((packed >> b) & 1) << 31)).to(
                tl.float32, bitcast=True)
            acc_r += (xbi_r ^ (((packed_r >> b) & 1) << 31)).to(
                tl.float32, bitcast=True)
    tl.store(H + rows,
             tl.sum(acc, axis=1)
             * tl.load(SCALE + rows, mask=row_ok, other=0.0).to(tl.float32),
             mask=row_ok)
    tl.store(H_R + rows,
             tl.sum(acc_r, axis=1)
             * tl.load(SCALE_R + rows, mask=row_ok, other=0.0).to(tl.float32),
             mask=row_ok)


@triton.jit
def _word_pair_u(H, H_R, W, W_R, SCALE, SCALE_R, Y, BIAS,
                 COLS: tl.constexpr, OUT: tl.constexpr, WPR: tl.constexpr,
                 HAS_BIAS: tl.constexpr, BLOCK_OUT: tl.constexpr,
                 BLOCK_W: tl.constexpr):
    """Main + residual U projections fused into the final output.

    Y[o] = (sum_c H[c]*W[o,c])*SCALE[o]
         + (sum_c H_R[c]*W_R[o,c])*SCALE_R[o] (+ BIAS[o])
    """
    rows = tl.program_id(0) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    row_ok = rows < OUT
    wid = tl.arange(0, BLOCK_W)
    acc = tl.zeros((BLOCK_OUT, BLOCK_W), dtype=tl.float32)
    acc_r = tl.zeros((BLOCK_OUT, BLOCK_W), dtype=tl.float32)
    for w0 in range(0, WPR, BLOCK_W):
        words = w0 + wid
        wok = words < WPR
        wmask = row_ok[:, None] & wok[None, :]
        packed = tl.load(W + rows[:, None] * WPR + words[None, :],
                         mask=wmask, other=0)
        packed_r = tl.load(W_R + rows[:, None] * WPR + words[None, :],
                           mask=wmask, other=0)
        for b in tl.static_range(32):
            cols = words * 32 + b
            cok = cols < COLS
            hb = tl.load(H + cols, mask=cok, other=0.0).to(tl.float32)
            hbr = tl.load(H_R + cols, mask=cok, other=0.0).to(tl.float32)
            hbi = hb.to(tl.int32, bitcast=True)[None, :]
            hbri = hbr.to(tl.int32, bitcast=True)[None, :]
            acc += (hbi ^ (((packed >> b) & 1) << 31)).to(
                tl.float32, bitcast=True)
            acc_r += (hbri ^ (((packed_r >> b) & 1) << 31)).to(
                tl.float32, bitcast=True)
    value = (tl.sum(acc, axis=1)
             * tl.load(SCALE + rows, mask=row_ok, other=0.0).to(tl.float32)
             + tl.sum(acc_r, axis=1)
             * tl.load(SCALE_R + rows, mask=row_ok, other=0.0).to(tl.float32))
    if HAS_BIAS:
        value += tl.load(BIAS + rows, mask=row_ok, other=0.0).to(tl.float32)
    tl.store(Y + rows, value, mask=row_ok)


# (BLOCK_W, BLOCK_OUT, num_warps, num_stages), keyed by
# (kind, COLS, OUT, WPR) with kind in {V, U, Vp, Up} (Vp/Up are the fused
# residual pair kernels). Tuned on the RTX 4050 Laptop for this checkpoint's
# projection shapes; unknown shapes fall back to _DEFAULT_CFG.
_TUNED = {
    ("V", 4096, 544, 128): (8, 32, 8, 1),
    ("V", 4096, 208, 128): (32, 64, 4, 1),
    ("V", 4096, 824, 128): (32, 64, 4, 2),
    ("V", 12288, 824, 384): (32, 64, 4, 2),
    ("U", 544, 4096, 17): (8, 64, 4, 2),
    ("U", 208, 1024, 7): (8, 16, 4, 1),
    ("U", 824, 12288, 26): (16, 128, 4, 2),
    ("U", 824, 4096, 26): (16, 64, 4, 1),
    ("Vp", 4096, 544, 128): (32, 32, 4, 1),
    ("Vp", 4096, 208, 128): (16, 16, 8, 1),
    ("Vp", 4096, 824, 128): (16, 64, 4, 1),
    ("Vp", 12288, 824, 384): (16, 64, 4, 2),
    ("Up", 544, 4096, 17): (16, 32, 4, 1),
    ("Up", 208, 1024, 7): (8, 32, 4, 1),
    ("Up", 824, 12288, 26): (16, 128, 4, 2),
    ("Up", 824, 4096, 26): (16, 128, 4, 1),
}
_DEFAULT_CFG = {"V": (16, 64, 4, 2), "U": (16, 64, 4, 1),
                "Vp": (16, 64, 4, 2), "Up": (16, 64, 4, 1)}


def _cfg(kind, cols, out, wpr):
    return _TUNED.get((kind, cols, out, wpr),
                      _TUNED.get((kind[0], cols, out, wpr))
                      or _DEFAULT_CFG[kind])


def _launch(kind, x, input_scale, weights, scale, y, residual, bias,
            cols, out, wpr):
    block_w, block_out, warps, stages = _cfg(kind, cols, out, wpr)
    _word_gemv[(triton.cdiv(out, block_out),)](
        x, input_scale, weights, scale, y, residual, bias,
        cols, out, wpr, PRESCALE=input_scale is not None,
        RESIDUAL=residual is not None, HAS_BIAS=bias is not None,
        BLOCK_OUT=block_out, BLOCK_W=block_w, num_warps=warps,
        num_stages=stages)


def _launch_pair_v(x, input_scale, input_scale_r, weights, weights_r, scale,
                   scale_r, h, h_r, cols, out, wpr):
    block_w, block_out, warps, stages = _cfg("Vp", cols, out, wpr)
    _word_pair_v[(triton.cdiv(out, block_out),)](
        x, input_scale, input_scale_r, weights, weights_r, scale, scale_r,
        h, h_r, cols, out, wpr, PRESCALE=input_scale is not None,
        BLOCK_OUT=block_out, BLOCK_W=block_w, num_warps=warps,
        num_stages=stages)


def _launch_pair_u(h, h_r, weights, weights_r, scale, scale_r, y, bias,
                   cols, out, wpr):
    block_w, block_out, warps, stages = _cfg("Up", cols, out, wpr)
    _word_pair_u[(triton.cdiv(out, block_out),)](
        h, h_r, weights, weights_r, scale, scale_r, y, bias,
        cols, out, wpr, HAS_BIAS=bias is not None, BLOCK_OUT=block_out,
        BLOCK_W=block_w, num_warps=warps, num_stages=stages)


def _h2(module):
    """Second stage-1 buffer; only allocated the first time the residual
    pair is fused (both h vectors are live at once)."""
    buf = getattr(module, "_h2", None)
    if buf is None:
        buf = torch.empty_like(module._h)
        module._h2 = buf
    return buf


def word_decode(module, xf):
    in_cols, rank, out = (module._fcols["V"], module._fcols["U"],
                          module.out_features)
    bias = module.bias
    residual = module.residual
    # bias belongs to the final launch only, so it is folded into either the
    # main U projection or the fused residual one, never both.
    _launch("V", xf, module.v2.data, module.V_bits, module._s_vu,
            module._h, None, None, in_cols, rank, module.V_bits.shape[1])
    _launch("U", module._h, None, module.U_bits, module.u1.data,
            module._y, None, None if residual else bias, rank, out,
            module.U_bits.shape[1])
    y = module._y
    if residual:
        _launch("V", xf, module.v2_R.data, module.V_R_bits,
                module._s_vu_R, module._h, None, None, in_cols, rank,
                module.V_R_bits.shape[1])
        _launch("U", module._h, None, module.U_R_bits, module.u1_R.data,
                module._yR, module._y, bias, rank, out,
                module.U_R_bits.shape[1])
        y = module._yR
    return y


def word_pair_decode(module, xf):
    if not module.residual:
        return word_decode(module, xf)
    in_cols, rank, out = (module._fcols["V"], module._fcols["U"],
                          module.out_features)
    h_r = _h2(module)
    _launch_pair_v(xf, module.v2.data, module.v2_R.data,
                   module.V_bits, module.V_R_bits, module._s_vu,
                   module._s_vu_R, module._h, h_r, in_cols, rank,
                   module.V_bits.shape[1])
    _launch_pair_u(module._h, h_r, module.U_bits, module.U_R_bits,
                   module.u1.data, module.u1_R.data, module._yR,
                   module.bias, rank, out, module.U_bits.shape[1])
    return module._yR
