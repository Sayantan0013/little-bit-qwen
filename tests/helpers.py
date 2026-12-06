"""Shared fixtures: real LittleBitLinear modules with loaded BF16 state.

LittleBit is a read-only external dependency. Its ``quantization`` package
has an import cycle (``utils`` -> ``quant_util`` -> ``modules`` -> ``utils``),
so the known-working order imports ``quantization.utils.quant_util`` before
the modules package.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

LITTLEBIT_REPO = Path("/home/neo/Projects/LittleBit")
if str(LITTLEBIT_REPO) not in sys.path:
    sys.path.insert(0, str(LITTLEBIT_REPO))

import quantization.utils.quant_util  # noqa: E402,F401  (must precede modules)
from quantization.functions import STEBinary  # noqa: E402
from quantization.modules.littlebit import LittleBitLinear  # noqa: E402


def make_linear(
    out_features=95,
    in_features=70,
    split=64,
    bias=True,
    residual=True,
    seed=0,
):
    """Build an inference-mode LittleBitLinear like a loaded checkpoint.

    Construction follows Micella's real-module fixture: ``nn.Linear`` ->
    ``__quant_convert__`` -> BF16 state. The loaded factor shapes are
    authoritative: ``split`` sizes U/V and their paired scale vectors, so a
    deliberately non-word-multiple rank (35) is representable even though
    ``__quant_convert__`` rounds its own split_dim down to a multiple of 8.
    """
    lin = nn.Linear(in_features, out_features, bias=bias)
    lin.__class__ = LittleBitLinear
    lin.__quant_convert__(
        do_train=False,
        quant_func=STEBinary,
        split_dim=split,
        eff_bit=None,
        residual=residual,
    )
    lin.split_dim = split
    lin._split_dim_final = torch.tensor(split)

    shapes = {
        "U": (out_features, split),
        "V": (split, in_features),
        "u1": (1, out_features),
        "u2": (1, split),
        "v1": (1, split),
        "v2": (1, in_features),
    }
    if residual:
        shapes.update(
            {
                "U_R": (out_features, split),
                "V_R": (split, in_features),
                "u1_R": (1, out_features),
                "u2_R": (1, split),
                "v1_R": (1, split),
                "v2_R": (1, in_features),
            }
        )
    if bias:
        shapes["bias"] = (out_features,)

    # __quant_convert__ created meta parameters sized from its rounded split.
    # Rebuild only the mismatched shapes before loading the real state.
    for name, shape in shapes.items():
        current = getattr(lin, name, None)
        if current is not None and tuple(current.shape) != shape:
            setattr(lin, name, nn.Parameter(torch.empty(shape), requires_grad=False))

    generator = torch.Generator().manual_seed(seed)
    state = {name: torch.randn(shape, generator=generator) for name, shape in shapes.items()}
    for name in ("U", "V", "U_R", "V_R"):
        if name in state:
            state[name] = torch.randint(0, 2, shapes[name], generator=generator) * 2 - 1
    state = {name: value.to(torch.bfloat16) for name, value in state.items()}
    lin.load_state_dict(state, assign=True, strict=False)
    lin.to(torch.bfloat16)
    lin.eval()
    return lin
