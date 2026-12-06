"""Atomic replacement of loaded LittleBit projections with packed residency.

``pack_model`` validates every supported LittleBit factor in the whole model
before touching any module, packs the factors on CPU, deletes the unpacked
weight factors, and installs the approved ``word_pair_decode`` M=1 kernel.
Prefill (M>1) unpacks to ``x.dtype`` and runs the stock LittleBit equations.

The runtime must resolve the LittleBit import root before importing this
module; no Micella benchmark or repository path is imported here.
"""
import torch
import torch.nn as nn

try:
    import quantization.utils.quant_util  # noqa: F401  (must precede modules)
    from quantization.modules.littlebit import LittleBitLinear
except ImportError as exc:  # pragma: no cover - caller supplies the path
    raise ImportError(
        "add the LittleBit repository to sys.path before importing "
        "qwen1bit.packed_model"
    ) from exc

from .kernels.attention import patch_attention
from .kernels.layers import patch_decode_overheads
from .kernels.packed import word_pair_decode
from .packing import pack_signs, unpack_signs


def _unpack_eager(bits, cols, dtype):
    return unpack_signs(bits, cols, dtype)


try:  # prefill unpacks once per prompt; inductor fuses the passes
    _UNPACK = torch.compile(_unpack_eager, dynamic=False)
except Exception:  # no inductor: eager is slower but exact
    _UNPACK = _unpack_eager


def _unpack(bits, cols, dtype):
    """Compiled unpack when inductor works, otherwise eager for the process."""
    global _UNPACK
    try:
        return _UNPACK(bits, cols, dtype)
    except Exception:
        _UNPACK = _unpack_eager
        return _unpack_eager(bits, cols, dtype)


def _validate_module(module):
    """Return the factor list of one module, raising before any mutation."""
    u = getattr(module, "U", None)
    v = getattr(module, "V", None)
    if u is None or v is None:
        raise ValueError(f"{type(module).__name__} has no complete U/V factor pair")
    out_features, rank = u.shape
    in_features = v.shape[1]
    if v.shape[0] != rank:
        raise ValueError(
            f"V factor has {v.shape[0]} rows but U expects rank {rank}"
        )
    if out_features != module.out_features:
        raise ValueError(
            f"U factor has {out_features} rows, out_features is {module.out_features}"
        )
    if in_features != module.in_features:
        raise ValueError(
            f"V factor has {in_features} columns, in_features is {module.in_features}"
        )
    if rank <= 0 or in_features <= 0:
        raise ValueError(f"empty factor rank {rank} / columns {in_features}")

    factors = [("U", u), ("V", v)]
    scales = {
        "u1": (1, out_features),
        "u2": (1, rank),
        "v1": (1, rank),
        "v2": (1, in_features),
    }
    if module.residual:
        u_r = getattr(module, "U_R", None)
        v_r = getattr(module, "V_R", None)
        if u_r is None or v_r is None:
            raise ValueError("residual module is missing its U_R/V_R factor pair")
        if u_r.shape != u.shape or v_r.shape != v.shape:
            raise ValueError("residual factors do not match the main factor shapes")
        factors += [("U_R", u_r), ("V_R", v_r)]
        scales.update(
            {
                "u1_R": (1, out_features),
                "u2_R": (1, rank),
                "v1_R": (1, rank),
                "v2_R": (1, in_features),
            }
        )
    elif getattr(module, "U_R", None) is not None or getattr(module, "V_R", None) is not None:
        raise ValueError("non-residual module unexpectedly carries residual factors")

    for name, shape in scales.items():
        tensor = getattr(module, name, None)
        if tensor is None or tuple(tensor.shape) != shape:
            raise ValueError(f"{name} shape does not match the U/V factors")
    if module.bias is not None and tuple(module.bias.shape) != (out_features,):
        raise ValueError("bias shape does not match out_features")

    for name, tensor in factors:
        if not bool(tensor.detach().abs().eq(1).all()):
            raise ValueError(f"{name} factor is not exactly +-1; cannot pack")
    return factors


def _install(module, packed, cols):
    dtype = module.v1.dtype
    device = module.v1.device
    out_features = module.out_features
    for name, words, factor_device in packed:
        module.register_buffer(f"{name}_bits", words.to(factor_device), persistent=False)
        delattr(module, name)
    module._fcols = cols
    module.register_buffer(
        "_s_vu", module.v1.data * module.u2.data, persistent=False
    )
    module.register_buffer(
        "_h", torch.empty(cols["U"], dtype=dtype, device=device), persistent=False
    )
    module.register_buffer(
        "_y", torch.empty(out_features, dtype=dtype, device=device), persistent=False
    )
    if module.residual:
        module.register_buffer(
            "_s_vu_R", module.v1_R.data * module.u2_R.data, persistent=False
        )
        module.register_buffer(
            "_yR", torch.empty(out_features, dtype=dtype, device=device),
            persistent=False,
        )
    module._packed = True
    module.__class__ = _PackedLittleBitLinear


def pack_model(model):
    """Pack every supported LittleBitLinear factor in ``model`` (in place).

    Returns ``(n_tensors_packed, bytes_saved)``; a model that already carries
    packed modules is left untouched and reports ``(0, 0)``. All validation
    and CPU packing happen before the first module is mutated, so an invalid
    factor leaves the whole model in its original class and state. Pack before
    moving the model to CUDA.
    """
    modules = [m for m in model.modules() if isinstance(m, LittleBitLinear)]
    if any(getattr(m, "_packed", False) for m in modules):
        return 0, 0

    pending = []
    n_tensors = bytes_saved = 0
    for module in modules:
        factors = _validate_module(module)
        packed = []
        cols = {}
        for name, tensor in factors:
            words = pack_signs(tensor.detach().to("cpu", torch.float32))
            cols[name] = tensor.shape[1]
            packed.append((name, words, tensor.device))
            n_tensors += 1
            bytes_saved += (
                tensor.numel() * tensor.element_size() - words.numel() * 4
            )
        pending.append((module, packed, cols))

    for module, packed, cols in pending:
        _install(module, packed, cols)
    return n_tensors, bytes_saved


def patch_model(model):
    """Install the decode support patches: overheads then attention registry."""
    patch_decode_overheads(model, model.config.max_position_embeddings)
    patch_attention()


class _PackedLittleBitLinear(LittleBitLinear):
    """LittleBitLinear reading resident int32 words after ``pack_model``."""

    _packed_decode = word_pair_decode

    def forward(self, x):
        # The decode kernels are single-vector GEMV, so only one token at a
        # time takes the packed path; anything else uses the exact prefill.
        if x.is_cuda and x.shape[:-1] and x.shape[-2] == 1 and x.numel() == self.in_features:
            return self._packed_decode(x.reshape(-1)).reshape(x.shape[:-1] + (self.out_features,))
        return self._prefill(x)

    def _prefill(self, x):
        *seqlen, hidden = x.shape
        x2 = x.reshape(-1, hidden)
        cols = self._fcols
        v = _unpack(self.V_bits, cols["V"], x.dtype)
        h = (x2 * self.v2) @ v.t() * self._s_vu
        u = _unpack(self.U_bits, cols["U"], x.dtype)
        y = (h @ u.t()) * self.u1
        if self.residual:
            v_r = _unpack(self.V_R_bits, cols["V_R"], x.dtype)
            h_r = (x2 * self.v2_R) @ v_r.t() * self._s_vu_R
            u_r = _unpack(self.U_R_bits, cols["U_R"], x.dtype)
            y = y + (h_r @ u_r.t()) * self.u1_R
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*seqlen, self.out_features)

    def state_dict(self, *args, **kwargs):
        # Packed words and unpacked factors stay out of checkpoints; the base
        # implementation persists the surviving ordinary weights/bias only.
        return nn.Module.state_dict(self, *args, **kwargs)
