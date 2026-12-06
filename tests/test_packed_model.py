"""Model-level tests: real LittleBitLinear modules replaced by packed ones."""
import copy
import unittest

import torch
import torch.nn as nn
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from tests.helpers import LittleBitLinear, make_linear

from qwen1bit.kernels.attention import qwen_attention
from qwen1bit.kernels.packed import word_pair_decode
from qwen1bit.packed_model import pack_model, patch_model

CUDA = torch.cuda.is_available()
LIMIT = 2e-2
IN_COLS = 70
OUT_COLS = 95
FACTORS = ("U", "V", "U_R", "V_R")


def snapshot(module):
    return {
        "class": type(module),
        "factors": {
            name: getattr(module, name).detach().clone()
            for name in FACTORS
            if getattr(module, name, None) is not None
        },
    }


class PackModelTest(unittest.TestCase):
    def assertSameModule(self, module, snap, label):
        self.assertIs(type(module), snap["class"], label)
        self.assertFalse(getattr(module, "_packed", False), label)
        self.assertFalse(hasattr(module, "V_bits"), label)
        self.assertEqual(
            [name for name in FACTORS if getattr(module, name, None) is not None],
            list(snap["factors"]),
            label,
        )
        for name, tensor in snap["factors"].items():
            self.assertTrue(torch.equal(getattr(module, name).detach(), tensor), label)

    def test_pack_counts_bytes_and_state_dict(self):
        source = make_linear()
        factors = snapshot(source)["factors"]
        packed = make_linear()
        n_tensors, saved = pack_model(packed)

        self.assertEqual((n_tensors, saved > 0), (4, True))
        expected_saved = sum(
            t.numel() * t.element_size() - ((t.shape[1] + 31) // 32) * t.shape[0] * 4
            for t in factors.values()
        )
        self.assertEqual(saved, expected_saved)
        self.assertEqual(pack_model(packed), (0, 0))

        state = torch.nn.Module.state_dict(packed)
        self.assertFalse(any(key.endswith("_bits") for key in state))
        saved_state = packed.state_dict()
        self.assertFalse(any(key.endswith("_bits") for key in saved_state))
        for name in FACTORS:
            self.assertFalse(hasattr(packed, name), name)
        self.assertIn("bias", saved_state)
        self.assertIn("u1", saved_state)

        self.assertEqual(packed.V_bits.dtype, torch.int32)
        self.assertTrue(packed.V_bits.is_contiguous())
        self.assertEqual(tuple(packed.V_bits.shape), (64, 3))
        self.assertEqual(tuple(packed.U_bits.shape), (95, 2))
        self.assertEqual(tuple(packed.V_R_bits.shape), (64, 3))
        self.assertEqual(tuple(packed.U_R_bits.shape), (95, 2))
        self.assertEqual(
            packed._fcols,
            {"V": IN_COLS, "U": 64, "V_R": IN_COLS, "U_R": 64},
        )
        self.assertEqual(tuple(packed._h.shape), (64,))
        self.assertEqual(tuple(packed._y.shape), (OUT_COLS,))
        self.assertEqual(tuple(packed._yR.shape), (OUT_COLS,))
        self.assertTrue(torch.equal(packed._s_vu, source.v1.data * source.u2.data))
        self.assertIs(type(packed).__dict__["_packed_decode"], word_pair_decode)

    def test_cpu_prefill_matches_unmodified_reference(self):
        cases = (
            {"residual": True, "bias": True, "split": 64},
            {"residual": True, "bias": False, "split": 64},
            {"residual": False, "bias": True, "split": 64},
            {"residual": False, "bias": False, "split": 64},
            {"residual": True, "bias": True, "split": 35},
        )
        generator = torch.Generator().manual_seed(7)
        for kwargs in cases:
            with self.subTest(**kwargs):
                reference = copy.deepcopy(make_linear(**kwargs)).eval()
                packed = make_linear(**kwargs)
                n_tensors, _ = pack_model(packed)
                self.assertEqual(n_tensors, 4 if kwargs["residual"] else 2)
                x = torch.randn(5, IN_COLS, generator=generator).to(torch.bfloat16)
                expected = reference(x)
                actual = packed(x)
                self.assertEqual(actual.shape, (5, OUT_COLS))
                self.assertTrue(torch.equal(actual, expected))
                batched = torch.randn(1, 4, IN_COLS, generator=generator).to(torch.bfloat16)
                self.assertTrue(torch.equal(packed(batched), reference(batched)))

    def test_non_word_multiple_rank_keeps_actual_shapes(self):
        reference = copy.deepcopy(make_linear(split=35)).eval()
        packed = make_linear(split=35)
        pack_model(packed)
        self.assertEqual(tuple(packed.V_bits.shape), (35, 3))
        self.assertEqual(tuple(packed.U_bits.shape), (95, 2))
        self.assertEqual(tuple(packed._h.shape), (35,))
        self.assertEqual(packed._fcols["U"], 35)
        x = torch.randn(3, IN_COLS, generator=torch.Generator().manual_seed(8))
        actual = packed(x.to(torch.bfloat16))
        self.assertTrue(torch.equal(actual, reference(x.to(torch.bfloat16))))

    def test_invalid_second_module_is_atomic(self):
        first = make_linear()
        second = make_linear(bias=False)
        with torch.no_grad():
            second.V.data[0, 0] = 3
        model = nn.Sequential(first, second)
        before = [snapshot(module) for module in model]

        with self.assertRaises(ValueError):
            pack_model(model)

        for module, snap in zip(model, before):
            self.assertSameModule(module, snap, type(module).__name__)
        x = torch.randn(2, IN_COLS, generator=torch.Generator().manual_seed(9))
        x = x.to(torch.bfloat16)
        for module in model:
            self.assertEqual(module(x).shape, (2, OUT_COLS))

    def test_missing_residual_factor_raises_before_mutation(self):
        module = make_linear()
        delattr(module, "U_R")
        before = snapshot(module)
        with self.assertRaises(ValueError):
            pack_model(module)
        self.assertIs(type(module), LittleBitLinear)
        self.assertSameModule(module, before, "missing U_R")

    def test_non_residual_module_with_residual_factor_raises(self):
        module = make_linear(residual=False)
        module.U_R = nn.Parameter(torch.ones(OUT_COLS, 64), requires_grad=False)
        with self.assertRaises(ValueError):
            pack_model(module)
        self.assertIs(type(module), LittleBitLinear)
        self.assertFalse(hasattr(module, "V_bits"))


@unittest.skipUnless(CUDA, "CUDA is required for the packed decode kernels")
class PackedDecodeTest(unittest.TestCase):
    def assertNormalized(self, actual, expected, label):
        actual = actual.float()
        expected = expected.float()
        error = (actual - expected).abs().max() / expected.abs().max().clamp_min(1e-6)
        self.assertLess(
            error.item(),
            LIMIT,
            f"{label}: normalized max relative error {error.item():.6f}",
        )

    def build_pair(self, **kwargs):
        reference = copy.deepcopy(make_linear(**kwargs)).cuda().eval()
        packed = make_linear(**kwargs)
        pack_model(packed)
        packed = packed.cuda()
        return reference, packed

    def test_m1_matches_reference_with_and_without_residual_bias(self):
        generator = torch.Generator().manual_seed(11)
        for residual in (False, True):
            for bias in (False, True):
                with self.subTest(residual=residual, bias=bias):
                    reference, packed = self.build_pair(residual=residual, bias=bias)
                    x = (
                        torch.randn(1, 1, IN_COLS, generator=generator)
                        .to(torch.bfloat16)
                        .cuda()
                    )
                    actual = packed(x)
                    expected = reference(x)
                    self.assertEqual(actual.shape, (1, 1, OUT_COLS))
                    self.assertEqual(actual.dtype, torch.bfloat16)
                    self.assertNormalized(actual, expected, "M=1")
                    self.assertEqual(packed._h.device.type, "cuda")
                    self.assertEqual(packed._y.device.type, "cuda")
                    if residual:
                        self.assertEqual(tuple(packed._h2.shape), (64,))
                        self.assertEqual(packed._h2.device.type, "cuda")
                    else:
                        self.assertFalse(hasattr(packed, "_h2"))

    def test_m1_non_word_multiple_rank(self):
        reference, packed = self.build_pair(split=35, residual=True, bias=True)
        self.assertEqual(tuple(packed.V_bits.shape), (35, 3))
        self.assertEqual(tuple(packed.U_bits.shape), (95, 2))
        self.assertEqual(tuple(packed._h.shape), (35,))
        x = (
            torch.randn(1, 1, IN_COLS, generator=torch.Generator().manual_seed(12))
            .to(torch.bfloat16)
            .cuda()
        )
        self.assertNormalized(packed(x), reference(x), "rank 35 M=1")

    def test_batched_single_token_uses_exact_prefill(self):
        reference, packed = self.build_pair(residual=True, bias=True)
        x = (
            torch.randn(2, 1, IN_COLS, generator=torch.Generator().manual_seed(22))
            .to(torch.bfloat16)
            .cuda()
        )
        actual = packed(x)
        self.assertEqual(actual.shape, (2, 1, OUT_COLS))
        self.assertNormalized(actual, reference(x), "batched single token")

    def test_repeated_inputs_return_fresh_results_and_keep_bits(self):
        reference, packed = self.build_pair(residual=True, bias=True)
        generator = torch.Generator().manual_seed(21)
        x1 = torch.randn(1, 1, IN_COLS, generator=generator).to(torch.bfloat16).cuda()
        x2 = torch.randn(1, 1, IN_COLS, generator=generator).to(torch.bfloat16).cuda()

        first = packed(x1).clone()
        bits = {name: getattr(packed, f"{name}_bits").clone() for name in FACTORS}
        second = packed(x2).clone()

        self.assertNormalized(first, reference(x1), "first call")
        self.assertNormalized(second, reference(x2), "second call")
        self.assertGreater((second.float() - first.float()).abs().max().item(), 1e-3)
        for name, tensor in bits.items():
            self.assertTrue(
                torch.equal(getattr(packed, f"{name}_bits"), tensor), name
            )


class PatchModelTest(unittest.TestCase):
    def test_composes_support_patches_at_config_max_positions(self):
        import transformers.modeling_utils as modeling_utils

        original = modeling_utils.ALL_ATTENTION_FUNCTIONS["sdpa"]
        self.addCleanup(
            modeling_utils.ALL_ATTENTION_FUNCTIONS.__setitem__, "sdpa", original
        )
        config = Qwen3Config(
            hidden_size=64,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=64,
            max_position_embeddings=8,
        )

        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = config
                self.rope = Qwen3RotaryEmbedding(config)

        model = TinyModel()
        patch_model(model)

        self.assertIs(modeling_utils.ALL_ATTENTION_FUNCTIONS["sdpa"], qwen_attention)
        self.assertEqual(tuple(model.rope._cos_tab.shape), (8, 64))
        self.assertEqual(tuple(model.rope._sin_tab.shape), (8, 64))
        position_ids = torch.tensor([[0, 7]], dtype=torch.long)
        cos, sin = model.rope(torch.zeros(1, 2, 64), position_ids)
        self.assertTrue(torch.equal(cos[0, 1], model.rope._cos_tab[7]))
        self.assertTrue(torch.equal(sin[0, 1], model.rope._sin_tab[7]))


if __name__ == "__main__":
    unittest.main()
