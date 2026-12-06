"""Numerical and dispatch tests for the M=1 GQA decode attention path."""
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import transformers.modeling_utils as modeling_utils
from transformers.cache_utils import StaticCache
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3ForCausalLM,
    eager_attention_forward,
)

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


def _tiny_config():
    config = Qwen3Config(
        hidden_size=NUM_HEADS * HEAD_DIM,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        num_hidden_layers=1,
        vocab_size=64,
    )
    config._attn_implementation = "sdpa"
    return config


def _tiny_model_config():
    config = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=2,
        vocab_size=64,
        max_position_embeddings=64,
    )
    config._attn_implementation = "sdpa"
    return config


def _decode_cache_mask(config, max_len, valid):
    """Real Transformers mask for a StaticCache decode step."""
    position_ids = torch.arange(valid, valid + 1, device="cuda").unsqueeze(0)
    cache = StaticCache(config=config, max_cache_len=max_len)
    k = torch.zeros(1, KV_HEADS, valid, HEAD_DIM, dtype=torch.bfloat16,
                    device="cuda")
    v = torch.zeros_like(k)
    cache.update(k, v, 0,
                 {"cache_position": torch.arange(valid, device="cuda")})
    return create_causal_mask(
        config,
        torch.zeros(1, 1, config.hidden_size, dtype=torch.bfloat16,
                    device="cuda"),
        torch.ones(1, valid, dtype=torch.long, device="cuda"),
        cache,
        position_ids=position_ids,
    )


def _randn(*shape, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=generator,
                       dtype=torch.bfloat16).cuda()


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

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_boolean_decode_cache_mask_matches_sdpa(self):
        """Transformers 5.x supplies a bool keep-mask for padded caches."""
        registry, _ = _patch_registry(self)
        interface = registry["sdpa"]
        module = attention_module()
        max_len, valid = 16, 9
        mask = _decode_cache_mask(_tiny_config(), max_len, valid)
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(tuple(mask.shape), (1, 1, 1, max_len))
        self.assertTrue(mask[..., :valid].all())
        self.assertFalse(mask[..., valid:].any())

        q = _randn(1, NUM_HEADS, 1, HEAD_DIM, seed=9001)
        k = _randn(1, KV_HEADS, max_len, HEAD_DIM, seed=9002)
        v = _randn(1, KV_HEADS, max_len, HEAD_DIM, seed=9003)
        out, _ = interface(module, q, k, v, attention_mask=mask,
                           scaling=HEAD_DIM ** -0.5)
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             enable_gqa=True)
        error = (out.float() - ref.float()).abs().max().item()
        self.assertLess(error, LIMIT)

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_maskless_prefill_matches_causal_sdpa(self):
        """Transformers 5.x omits the mask for an unpadded prefill."""
        registry, _ = _patch_registry(self)
        interface = registry["sdpa"]
        module = attention_module()
        config = _tiny_config()
        q_len = 17
        mask = create_causal_mask(
            config,
            torch.zeros(1, q_len, config.hidden_size, dtype=torch.bfloat16,
                        device="cuda"),
            torch.ones(1, q_len, dtype=torch.long, device="cuda"),
            None,
            position_ids=torch.arange(q_len, device="cuda").unsqueeze(0),
        )
        self.assertIsNone(mask)

        q = _randn(1, NUM_HEADS, q_len, HEAD_DIM, seed=9101)
        k = _randn(1, KV_HEADS, q_len, HEAD_DIM, seed=9102)
        v = _randn(1, KV_HEADS, q_len, HEAD_DIM, seed=9103)
        out, _ = interface(module, q, k, v, attention_mask=None,
                           scaling=HEAD_DIM ** -0.5)
        ref = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True).transpose(1, 2)
        error = (out.float() - ref.float()).abs().max().item()
        self.assertLess(error, LIMIT)

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_tiny_qwen_static_cache_prefill_and_decode_match_sdpa(self):
        """End-to-end HF masks: empty-cache prefill (None) then bool decode."""
        config = _tiny_model_config()
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.cuda.set_rng_state, torch.cuda.get_rng_state())
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(config).to("cuda").eval()
        ids = torch.randint(0, config.vocab_size, (1, 5), device="cuda")
        step = torch.randint(0, config.vocab_size, (1, 1), device="cuda")
        prefill_mask = torch.ones(1, 5, dtype=torch.long, device="cuda")
        decode_mask = torch.ones(1, 6, dtype=torch.long, device="cuda")
        with torch.no_grad():
            cache = StaticCache(config=config, max_cache_len=8)
            ref = model(input_ids=ids, past_key_values=cache, use_cache=True,
                        attention_mask=prefill_mask).logits
            ref_next = model(input_ids=step, past_key_values=cache,
                             use_cache=True, attention_mask=decode_mask).logits

        _patch_registry(self)
        with torch.no_grad():
            cache = StaticCache(config=config, max_cache_len=8)
            got = model(input_ids=ids, past_key_values=cache, use_cache=True,
                        attention_mask=prefill_mask).logits
            got_next = model(input_ids=step, past_key_values=cache,
                             use_cache=True, attention_mask=decode_mask).logits

        self.assertTrue(hasattr(model.model.layers[0].self_attn, "_attn_out"))
        self.assertLess((got - ref).abs().max().item(), LIMIT)
        self.assertLess((got_next - ref_next).abs().max().item(), LIMIT)

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_maskless_chunk_with_past_aligns_causal_diagonal(self):
        """A no-mask q_len>1 chunk after a past prefix keeps past keys."""
        registry, _ = _patch_registry(self)
        interface = registry["sdpa"]
        module = attention_module()
        q_len, key_len = 5, 12
        q = _randn(1, NUM_HEADS, q_len, HEAD_DIM, seed=9201)
        k = _randn(1, KV_HEADS, key_len, HEAD_DIM, seed=9202)
        v = _randn(1, KV_HEADS, key_len, HEAD_DIM, seed=9203)
        out, _ = interface(module, q, k, v, attention_mask=None,
                           scaling=HEAD_DIM ** -0.5)

        keys = torch.arange(key_len, device="cuda")
        queries = torch.arange(key_len - q_len, key_len, device="cuda")
        allowed = keys.unsqueeze(0) <= queries.unsqueeze(1)
        mask = torch.zeros(1, 1, q_len, key_len, dtype=torch.bfloat16,
                           device="cuda")
        mask.masked_fill_(~allowed, torch.finfo(torch.bfloat16).min)
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             enable_gqa=True).transpose(1, 2)
        error = (out.float() - ref.float()).abs().max().item()
        self.assertLess(error, LIMIT)

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_boolean_prefill_mask_keeps_true_positions(self):
        """Bool masks must mean keep on the eager fallback too."""
        registry, _ = _patch_registry(self)
        interface = registry["sdpa"]
        module = attention_module()
        config = _tiny_config()
        q_len = 5
        padding = torch.ones(1, q_len, dtype=torch.long, device="cuda")
        padding[0, 2] = 0
        mask = create_causal_mask(
            config,
            torch.zeros(1, q_len, config.hidden_size, dtype=torch.bfloat16,
                        device="cuda"),
            padding,
            None,
            position_ids=torch.arange(q_len, device="cuda").unsqueeze(0),
        )
        self.assertEqual(mask.dtype, torch.bool)
        self.assertFalse(mask[..., 2].any())

        q = _randn(1, NUM_HEADS, q_len, HEAD_DIM, seed=9301)
        k = _randn(1, KV_HEADS, q_len, HEAD_DIM, seed=9302)
        v = _randn(1, KV_HEADS, q_len, HEAD_DIM, seed=9303)
        k[:, :, 2, :] = 5.0
        v[:, :, 2, :] = 50.0
        out, _ = interface(module, q, k, v, attention_mask=mask,
                           scaling=HEAD_DIM ** -0.5)
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             enable_gqa=True).transpose(1, 2)
        error = (out.float() - ref.float()).abs().max().item()
        self.assertLess(error, LIMIT)


if __name__ == "__main__":
    unittest.main()
