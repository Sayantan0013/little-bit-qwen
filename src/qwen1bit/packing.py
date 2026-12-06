"""Exact LSB-first packing of LittleBit +-1 sign factors into int32 words."""

import torch

_WORD_BITS = 32


def _word_count(cols: int) -> int:
    return (cols + _WORD_BITS - 1) // _WORD_BITS


def pack_signs(t: torch.Tensor) -> torch.Tensor:
    """Pack ``(rows, cols)`` +-1 values into contiguous ``(rows, ceil(cols/32))`` int32.

    Bit ``j`` of word ``j // 32`` stores element ``j`` LSB-first: +1 is bit 0
    and -1 is bit 1. Tail padding is +1. Words are accumulated in int64 so bit
    31 never relies on int32 overflow.
    """
    if t.ndim != 2:
        raise ValueError(f"expected a 2-D sign tensor, got shape {tuple(t.shape)}")
    if not bool(torch.all((t == 1) | (t == -1))):
        raise ValueError("sign tensor must contain only +1 and -1")

    rows, cols = t.shape
    words = _word_count(cols)
    bits = (1 - t.to(torch.int64)) // 2
    pad = words * _WORD_BITS - cols
    if pad:
        bits = torch.cat([bits, bits.new_zeros((rows, pad))], dim=1)
    bits = bits.reshape(rows, words, _WORD_BITS)
    weights = 1 << torch.arange(_WORD_BITS, dtype=torch.int64, device=t.device)
    return (bits * weights).sum(dim=-1, dtype=torch.int64).to(torch.int32).contiguous()


def unpack_signs(
    packed: torch.Tensor, cols: int, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Restore ``(rows, cols)`` +-1 values in ``dtype`` from ``pack_signs`` output."""
    if packed.ndim != 2:
        raise ValueError(f"expected a 2-D packed tensor, got shape {tuple(packed.shape)}")
    if cols < 0:
        raise ValueError(f"cols must be non-negative, got {cols}")
    words = _word_count(cols)
    if packed.shape[1] != words:
        raise ValueError(
            f"packed second dimension {packed.shape[1]} != {words} words for {cols} columns"
        )

    rows = packed.shape[0]
    shifts = torch.arange(_WORD_BITS, dtype=torch.int32, device=packed.device)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    bits = bits.reshape(rows, words * _WORD_BITS)[:, :cols]
    return (1 - 2 * bits).to(dtype)
