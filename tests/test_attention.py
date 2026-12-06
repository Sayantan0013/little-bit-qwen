"""Numerical and dispatch tests for the M=1 GQA decode attention path."""
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import transformers.modeling_utils as modeling_utils
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

from qwen1bit.kernels.attention import patch_attention, qwen_attention

CUDA = torch.cuda.is_available()
LIMIT = 2e-2
HEAD_DIM = 128
KV_HEADS = 8
HEAD_GROUP = 4
NUM_HEADS = KV_HEADS * HEAD_GROUP
CASES = ((256, 1), (256, 17), (256, 64), (256, 255),
         (110, 100), (32, 8), (32, 31), (100, 99))


def attention_module():
    return SimpleNamespace(num_key_value_groups=HEAD_GROUP, training=False)


def _patch_registry(test_case):
    """Install the adapter and restore the exact process-wide registry state."""
    registry = modeling_utils.ALL_ATTENTION_FUNCTIONS
    original = registry["sdpa"]
    had_local = "sdpa" in registry._local_mapping
    previous_local = registry._local_mapping.get("sdpa")

    def restore():
        if had_local:
            registry["sdpa"] = previous_local
        else:
            registry._local_mapping.pop("sdpa", None)

    test_case.addCleanup(restore)
    patch_attention()
    return registry, original


def _inputs(max_len, valid):
    generator = torch.Generator(device="cpu").manual_seed(max_len * 1000 + valid)
    q = torch.randn(1, NUM_HEADS, 1, HEAD_DIM, generator=generator,
                    dtype=torch.bfloat16).cuda()
    k = torch.randn(1, KV_HEADS, max_len, HEAD_DIM, generator=generator,
                    dtype=torch.bfloat16).cuda()
    v = torch.randn(1, KV_HEADS, max_len, HEAD_DIM, generator=generator,
                    dtype=torch.bfloat16).cuda()
    mask = torch.zeros(1, 1, 1, max_len, dtype=torch.bfloat16, device="cuda")
    mask[..., valid:] = torch.finfo(torch.bfloat16).min
    return q, k, v, mask


class AttentionDispatchTest(unittest.TestCase):

    def test_patch_attention_installs_gqa_interface(self):
        registry, original = _patch_registry(self)
        self.assertIs(registry["sdpa"], qwen_attention)
        self.assertIs(
            registry.get_interface("sdpa", eager_attention_forward),
            qwen_attention,
        )
        self.assertIsNot(original, qwen_attention)

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_masked_gqa_decode_matches_sdpa(self):
        registry, _ = _patch_registry(self)
        interface = registry["sdpa"]
        module = attention_module()
        for max_len, valid in CASES:
            with self.subTest(max_len=max_len, valid=valid):
                q, k, v, mask = _inputs(max_len, valid)
                out, weights = interface(
                    module, q, k, v, attention_mask=mask,
                    scaling=HEAD_DIM ** -0.5)
                ref = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, enable_gqa=True)
                self.assertIsNone(weights)
                self.assertEqual(out.shape, (1, NUM_HEADS, 1, HEAD_DIM))
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertEqual(out.data_ptr(), module._attn_out.data_ptr())
                error = (out.float() - ref.float()).abs().max().item()
                self.assertLess(error, LIMIT)

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_non_decode_shapes_use_qwen_eager_reference(self):
        registry, _ = _patch_registry(self)
        interface = registry["sdpa"]
        module = attention_module()
        generator = torch.Generator(device="cpu").manual_seed(7)
        q = torch.randn(1, NUM_HEADS, 17, HEAD_DIM, generator=generator,
                        dtype=torch.bfloat16).cuda()
        k = torch.randn(1, KV_HEADS, 256, HEAD_DIM, generator=generator,
                        dtype=torch.bfloat16).cuda()
        v = torch.randn(1, KV_HEADS, 256, HEAD_DIM, generator=generator,
                        dtype=torch.bfloat16).cuda()
        mask = torch.zeros(1, 1, 17, 256, dtype=torch.bfloat16, device="cuda")
        mask[..., 200:] = torch.finfo(torch.bfloat16).min
        out, weights = interface(module, q, k, v, attention_mask=mask,
                                 scaling=HEAD_DIM ** -0.5)
        expected, expected_weights = eager_attention_forward(
            module, q, k, v, mask, scaling=HEAD_DIM ** -0.5, dropout=0.0)
        self.assertTrue(torch.equal(out, expected))
        self.assertIsNotNone(weights)
        self.assertTrue(torch.equal(weights, expected_weights))
        self.assertFalse(hasattr(module, "_attn_out"))

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_no_mask_and_cpu_decode_use_qwen_eager_reference(self):
        registry, _ = _patch_registry(self)
        interface = registry["sdpa"]
        module = attention_module()
        generator = torch.Generator(device="cpu").manual_seed(11)
        q = torch.randn(1, NUM_HEADS, 1, HEAD_DIM, generator=generator,
                        dtype=torch.bfloat16).cuda()
        k = torch.randn(1, KV_HEADS, 32, HEAD_DIM, generator=generator,
                        dtype=torch.bfloat16).cuda()
        v = torch.randn(1, KV_HEADS, 32, HEAD_DIM, generator=generator,
                        dtype=torch.bfloat16).cuda()

        out, _ = interface(module, q, k, v, attention_mask=None,
                           scaling=HEAD_DIM ** -0.5)
        expected, _ = eager_attention_forward(
            module, q, k, v, None, scaling=HEAD_DIM ** -0.5, dropout=0.0)
        self.assertTrue(torch.equal(out, expected))
        self.assertFalse(hasattr(module, "_attn_out"))

        mask = torch.zeros(1, 1, 1, 32, dtype=torch.bfloat16)
        q_cpu, k_cpu, v_cpu = q.cpu(), k.cpu(), v.cpu()
        cpu_out, _ = interface(module, q_cpu, k_cpu, v_cpu,
                               attention_mask=mask, scaling=HEAD_DIM ** -0.5)
        cpu_expected, _ = eager_attention_forward(
            module, q_cpu, k_cpu, v_cpu, mask,
            scaling=HEAD_DIM ** -0.5, dropout=0.0)
        self.assertTrue(torch.equal(cpu_out, cpu_expected))
        self.assertFalse(hasattr(module, "_attn_out"))


if __name__ == "__main__":
    unittest.main()
