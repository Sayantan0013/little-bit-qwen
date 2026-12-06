"""Numerical tests for the decode layer helpers (RMSNorm, RoPE, LM head)."""
import unittest

import torch
from torch import nn
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)

from qwen1bit.kernels.layers import (
    fast_lm_head_forward,
    patch_decode_overheads,
    rmsnorm_triton,
    rope_table_forward,
)

CUDA = torch.cuda.is_available()
LIMIT = 2e-2
HIDDEN = 1030
VOCAB = 517
ROPE_DIM = 64
MAX_POS = 32
EPS = 1e-5


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        config = Qwen3Config(
            hidden_size=ROPE_DIM,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=ROPE_DIM,
            max_position_embeddings=MAX_POS,
        )
        self.rope_a = Qwen3RotaryEmbedding(config)
        self.rope_b = Qwen3RotaryEmbedding(config)
        self.norm = Qwen3RMSNorm(HIDDEN, eps=EPS)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)


def norm_reference(module, x):
    """Qwen3RMSNorm.forward math, independent of the installed patch."""
    xf = x.float()
    variance = xf.pow(2).mean(-1, keepdim=True)
    normed = (xf * torch.rsqrt(variance + module.variance_epsilon)).to(x.dtype)
    return (module.weight * normed).float()


class LayersTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        self.model = TinyModel().to(device="cuda", dtype=torch.bfloat16)
        generator = torch.Generator().manual_seed(3)
        with torch.no_grad():
            self.model.norm.weight.copy_(
                (1.0 + 0.1 * torch.randn(HIDDEN, generator=generator))
                .to(torch.bfloat16))
            self.model.lm_head.weight.copy_(
                (0.02 * torch.randn(VOCAB, HIDDEN, generator=generator))
                .to(torch.bfloat16))
        patch_decode_overheads(self.model, MAX_POS)

    def _lm_reference(self, x):
        weight = self.model.lm_head.weight.detach().float()
        return torch.matmul(x.reshape(-1, HIDDEN).float(), weight.t())

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_m1_norm_matches_reference_and_reuses_buffer(self):
        x1 = torch.randn(1, 1, HIDDEN, dtype=torch.bfloat16, device="cuda")
        out1 = self.model.norm(x1)
        first = out1.clone()
        self.assertIs(out1, self.model.norm._out_buf)
        self.assertEqual(out1.shape, (1, 1, HIDDEN))
        self.assertEqual(out1.dtype, torch.bfloat16)
        error = (out1.float() - norm_reference(self.model.norm, x1)).abs()
        self.assertLess(error.max().item(), LIMIT)

        x2 = torch.randn(1, 1, HIDDEN, dtype=torch.bfloat16, device="cuda")
        out2 = self.model.norm(x2)
        self.assertIs(out2, self.model.norm._out_buf)
        error = (out2.float() - norm_reference(self.model.norm, x2)).abs()
        self.assertLess(error.max().item(), LIMIT)
        self.assertFalse(torch.equal(first, out2.clone()))
        error = (first.float() - norm_reference(self.model.norm, x1)).abs()
        self.assertLess(error.max().item(), LIMIT)

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_prefill_norm_keeps_reference_math(self):
        x = torch.randn(1, 17, HIDDEN, dtype=torch.bfloat16, device="cuda")
        out = self.model.norm(x)
        expected = Qwen3RMSNorm.forward(self.model.norm, x)
        self.assertTrue(torch.equal(out, expected))
        self.assertFalse(hasattr(self.model.norm, "_out_buf"))

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_rmsnorm_triton_at_hidden_1030(self):
        weight = self.model.norm.weight.detach()
        x1 = torch.randn(1, HIDDEN, dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(x1)
        returned = rmsnorm_triton(x1, weight, EPS, out)
        self.assertIs(returned, out)
        self.assertEqual(out.shape, (1, HIDDEN))
        self.assertEqual(out.dtype, torch.bfloat16)
        xf = x1.float()
        reference = weight.float() * (
            xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS))
        self.assertLess((out.float() - reference).abs().max().item(), LIMIT)

        first = out.clone()
        x2 = torch.randn(1, HIDDEN, dtype=torch.bfloat16, device="cuda")
        rmsnorm_triton(x2, weight, EPS, out)
        xf = x2.float()
        reference = weight.float() * (
            xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS))
        self.assertLess((out.float() - reference).abs().max().item(), LIMIT)
        self.assertFalse(torch.equal(first, out.clone()))

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_rope_table_lookup_uses_requested_positions(self):
        x = torch.zeros(1, 2, ROPE_DIM, dtype=torch.bfloat16, device="cuda")
        position_ids = torch.tensor([[0, 7]], dtype=torch.long, device="cuda")
        cos, sin = rope_table_forward(self.model.rope_a, x, position_ids)
        self.assertEqual(cos.shape, (1, 2, ROPE_DIM))
        self.assertEqual(sin.shape, (1, 2, ROPE_DIM))
        self.assertEqual(cos.dtype, torch.bfloat16)
        self.assertEqual(sin.dtype, torch.bfloat16)
        self.assertEqual(self.model.rope_a._cos_tab.shape, (MAX_POS, ROPE_DIM))
        self.assertTrue(torch.equal(cos[0, 0], self.model.rope_a._cos_tab[0]))
        self.assertTrue(torch.equal(cos[0, 1], self.model.rope_a._cos_tab[7]))
        self.assertTrue(torch.equal(sin[0, 1], self.model.rope_a._sin_tab[7]))
        self.assertFalse(torch.equal(cos[0, 0], cos[0, 1]))
        self.assertIs(self.model.rope_a._cos_tab, self.model.rope_b._cos_tab)
        self.assertIs(self.model.rope_a._sin_tab, self.model.rope_b._sin_tab)

        bound_cos, bound_sin = self.model.rope_a(x, position_ids)
        self.assertTrue(torch.equal(bound_cos, cos))
        self.assertTrue(torch.equal(bound_sin, sin))

        expected_cos, expected_sin = Qwen3RotaryEmbedding.forward(
            self.model.rope_a, x, position_ids)
        self.assertLess(
            (cos.float() - expected_cos.float()).abs().max().item(), LIMIT)
        self.assertLess(
            (sin.float() - expected_sin.float()).abs().max().item(), LIMIT)

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_lm_head_matches_reference_and_two_inputs(self):
        x1 = torch.randn(1, 1, HIDDEN, dtype=torch.bfloat16, device="cuda")
        out1 = self.model.lm_head(x1)
        first = out1.clone()
        self.assertEqual(out1.shape, (1, 1, VOCAB))
        self.assertEqual(out1.dtype, torch.bfloat16)
        self.assertEqual(out1.device.type, "cuda")
        self.assertEqual(
            out1.data_ptr(), self.model.lm_head._logits_buf.data_ptr())
        error = (out1.float() - self._lm_reference(x1)).abs().max().item()
        self.assertLess(error, LIMIT)

        x2 = torch.randn(1, 1, HIDDEN, dtype=torch.bfloat16, device="cuda")
        out2 = self.model.lm_head(x2)
        error = (out2.float() - self._lm_reference(x2)).abs().max().item()
        self.assertLess(error, LIMIT)
        self.assertFalse(torch.equal(first, out2.clone()))

        direct = fast_lm_head_forward(self.model.lm_head, x1)
        self.assertEqual(
            direct.data_ptr(), self.model.lm_head._logits_buf.data_ptr())
        error = (direct.float() - self._lm_reference(x1)).abs().max().item()
        self.assertLess(error, LIMIT)


if __name__ == "__main__":
    unittest.main()
