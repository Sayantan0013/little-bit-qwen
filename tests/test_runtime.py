"""Generation-contract tests for QwenRuntime.

CPU fakes pin the call sequence (positions, logits_to_keep, cache freshness);
a tiny real Qwen3 on CUDA pins eager/graph token identity including the
graph warm-up tokens.
"""
import dataclasses
import unittest
from types import SimpleNamespace

import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from qwen1bit.runtime import GenerationResult, QwenRuntime

from tests.test_attention import _patch_registry, _tiny_model_config

CUDA = torch.cuda.is_available()
VOCAB = 64
EOS = 2
PROMPT_LEN = 2  # 'ab' tokenizes to two ids in FakeTokenizer
MARGIN = 8      # cache margin from the design contract


class FakeTokenizer:
    """Deterministic char-level tokenizer; supports int or list EOS ids."""

    def __init__(self, eos_token_id=EOS):
        self.eos_token_id = eos_token_id

    def __call__(self, text, **kwargs):
        if text == "@":  # tokenizes to nothing
            return SimpleNamespace(input_ids=[])
        return SimpleNamespace(input_ids=[1 + ord(c) % 50 for c in text])

    def decode(self, ids, **kwargs):
        return " ".join(f"t{i}" for i in ids)


class FakeModel:
    """Pure-CPU model double: records every forward, emits a fixed id script.

    ``flat=True`` emits identical logits for every vocab entry (argmax ties
    resolve to id 0) so temperature sampling has a non-degenerate choice.
    """

    def __init__(self, script, flat=False):
        self.script = list(script)
        self.flat = flat
        self.calls = []
        self.config = _tiny_model_config()
        self.device = torch.device("cpu")

    def forward(self, input_ids, *, cache_position=None, past_key_values=None,
                use_cache=False, logits_to_keep=None):
        self.calls.append({
            "input_ids": input_ids.tolist(),
            "positions": cache_position.tolist(),
            "cache": past_key_values,
            "use_cache": use_cache,
            "logits_to_keep": logits_to_keep,
        })
        next_id = self.script[len(self.calls) - 1]
        if self.flat:
            logits = torch.full((1, 1, VOCAB), 0.5)
        else:
            logits = torch.zeros(1, 1, VOCAB)
            logits[0, 0, next_id] = 10.0
        return SimpleNamespace(logits=logits)

    __call__ = forward


class EagerContractTest(unittest.TestCase):

    def setUp(self):
        self.model = None

    def make(self, script, eos=EOS):
        self.model = FakeModel(script)
        self.tokenizer = FakeTokenizer(eos_token_id=eos)
        return QwenRuntime(self.model, self.tokenizer)

    def test_two_token_request_counts_prefill_token(self):
        runtime = self.make([11, 12, 13, 14])
        result = runtime.generate("ab", max_new_tokens=2, use_graph=False)
        self.assertIsInstance(result, GenerationResult)
        self.assertEqual(result.token_ids, (11, 12))
        self.assertEqual(result.text, "t11 t12")
        self.assertGreaterEqual(result.decode_seconds, 0.0)
        self.assertIsInstance(result.decode_seconds, float)

        prefill = self.model.calls[0]
        self.assertEqual(prefill["logits_to_keep"], 1)
        self.assertEqual(prefill["positions"], [0, 1])
        self.assertEqual(prefill["input_ids"], [[48, 49]])
        self.assertTrue(prefill["use_cache"])

        decodes = self.model.calls[1:]
        self.assertEqual([c["positions"] for c in decodes], [[PROMPT_LEN]])
        self.assertEqual(decodes[0]["input_ids"], [[11]])

    def test_eos_stops_early_without_forwarding_eos(self):
        runtime = self.make([11, EOS, 99, 99, 99])
        result = runtime.generate("ab", max_new_tokens=10, use_graph=False)
        self.assertEqual(result.token_ids, (11, EOS))
        self.assertEqual(result.text, f"t11 t{EOS}")
        decodes = self.model.calls[1:]
        self.assertEqual([c["positions"] for c in decodes], [[PROMPT_LEN]])
        for call in decodes:
            self.assertNotIn(EOS, [t for row in call["input_ids"] for t in row])

    def test_list_eos_ids_stop_on_any_member(self):
        runtime = self.make([11, 7, 12, 13], eos=[EOS, 7])
        result = runtime.generate("ab", max_new_tokens=5, use_graph=False)
        self.assertEqual(result.token_ids, (11, 7))
        self.assertEqual(len(self.model.calls), 2)

    def test_eos_from_prefill_stops_immediately(self):
        runtime = self.make([EOS, 12, 13])
        result = runtime.generate("ab", max_new_tokens=8, use_graph=False)
        self.assertEqual(result.token_ids, (EOS,))
        self.assertEqual(len(self.model.calls), 1)

    def test_max_new_tokens_one_is_prefill_only(self):
        runtime = self.make([11, 12])
        result = runtime.generate("ab", max_new_tokens=1, use_graph=False)
        self.assertEqual(result.token_ids, (11,))
        self.assertEqual(len(self.model.calls), 1)

    def test_decode_positions_advance_by_one_and_never_repeat_zero(self):
        runtime = self.make([11, 12, 13, 14, 15])
        result = runtime.generate("ab", max_new_tokens=4, use_graph=False)
        self.assertEqual(result.token_ids, (11, 12, 13, 14))
        self.assertEqual([c["positions"] for c in self.model.calls],
                         [[0, 1], [2], [3], [4]])
        forwarded = [c["input_ids"] for c in self.model.calls[1:]]
        self.assertEqual(forwarded, [[[11]], [[12]], [[13]]])

    def test_repeated_generate_uses_fresh_independent_caches(self):
        runtime = self.make([11, 12, 13, 11, 12, 13])
        first = runtime.generate("ab", max_new_tokens=3, use_graph=False)
        boundary = len(self.model.calls)
        second = runtime.generate("ab", max_new_tokens=3, use_graph=False)
        run1, run2 = self.model.calls[:boundary], self.model.calls[boundary:]

        self.assertEqual(first.token_ids, (11, 12, 13))
        self.assertEqual(second.token_ids, first.token_ids)
        self.assertEqual(len(run1), len(run2))
        # fresh cache per call, shared inside one call, sized per contract
        self.assertIsNot(run1[0]["cache"], run2[0]["cache"])
        self.assertIs(run1[0]["cache"], run1[1]["cache"])
        self.assertIs(run2[0]["cache"], run2[1]["cache"])
        expected_len = PROMPT_LEN + 3 + MARGIN
        self.assertEqual(run1[0]["cache"].get_max_length(), expected_len)
        self.assertEqual(run2[0]["cache"].get_max_length(), expected_len)
        # second run replays the same position sequence, not a stale one
        self.assertEqual([c["positions"] for c in run1],
                         [c["positions"] for c in run2])

    def test_invalid_requests_rejected_before_any_forward(self):
        runtime = self.make([11, 12])
        with self.assertRaises(ValueError):
            runtime.generate("", max_new_tokens=4, use_graph=False)
        with self.assertRaises(ValueError):
            runtime.generate("ab", max_new_tokens=0, use_graph=False)
        with self.assertRaises(ValueError):
            runtime.generate("ab", max_new_tokens=-5, use_graph=False)
        with self.assertRaises(ValueError):
            runtime.generate("@", max_new_tokens=4, use_graph=False)
        self.assertEqual(self.model.calls, [])

    def test_graph_on_cpu_model_raises_clear_cuda_error(self):
        runtime = self.make([11, 12, 13, 14, 15])
        with self.assertRaises(ValueError) as ctx:
            runtime.generate("ab", max_new_tokens=5, use_graph=True)
        self.assertIn("CUDA", str(ctx.exception))
        self.assertEqual(self.model.calls, [])

    def test_negative_temperature_rejected_before_any_forward(self):
        runtime = self.make([11, 12])
        with self.assertRaises(ValueError) as ctx:
            runtime.generate("ab", max_new_tokens=2, use_graph=False,
                             temperature=-0.5)
        self.assertIn("temperature", str(ctx.exception))
        with self.assertRaises(ValueError):
            runtime.generate("ab", max_new_tokens=2, use_graph=False,
                             temperature=float("nan"))
        self.assertEqual(self.model.calls, [])

    def test_temperature_sampling_is_seeded_reproducible(self):
        # Flat logits: greedy argmax is id 0; a seeded temperature run draws
        # from the flat distribution and must replay identically per seed.
        # Script covers 3 generate calls (3 forwards each); values unused.
        model = FakeModel([0] * 9, flat=True)
        runtime = QwenRuntime(model, FakeTokenizer(eos_token_id=999))
        torch.manual_seed(0xC0FFEE)
        warm = runtime.generate("ab", max_new_tokens=3, use_graph=False,
                                temperature=1.0).token_ids
        torch.manual_seed(0xC0FFEE)
        again = runtime.generate("ab", max_new_tokens=3, use_graph=False,
                                 temperature=1.0).token_ids
        greedy = runtime.generate("ab", max_new_tokens=3,
                                  use_graph=False).token_ids
        self.assertEqual(warm, again)
        self.assertEqual(greedy, (0, 0, 0))
        self.assertNotEqual(warm, greedy)
        # first seeded draw is 35, not the greedy tie-break 0: prefill
        # selection must honor temperature, not just the decode loop
        self.assertEqual(warm[0], 35)
        self.assertTrue(all(0 <= t < VOCAB for t in warm))

    def test_generation_result_is_frozen(self):
        result = GenerationResult("x", (1, 2), 0.5)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.text = "y"

    def test_missing_littlebit_repo_rejected_before_any_download(self):
        with self.assertRaises(ValueError) as ctx:
            QwenRuntime.from_pretrained("no/such/model",
                                        littlebit_repo="no-such-littlebit-dir")
        self.assertIn("LittleBit", str(ctx.exception))


@unittest.skipUnless(CUDA, "requires CUDA")
class TinyQwenGraphTest(unittest.TestCase):
    """Real tiny Qwen3 on CUDA: the graph path must return EVERY token, in
    eager order, including the three warm-up steps."""

    @classmethod
    def setUpClass(cls):
        rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        torch.manual_seed(3)
        cls.model = Qwen3ForCausalLM(_tiny_model_config()).to("cuda")
        cls.model = cls.model.to(torch.bfloat16).eval()
        torch.set_rng_state(rng)
        torch.cuda.set_rng_state(cuda_rng)
        cls.tokenizer = FakeTokenizer(eos_token_id=None)

    def setUp(self):
        _patch_registry(self)
        self.runtime = QwenRuntime(self.model, self.tokenizer)

    def test_graph_five_tokens_keeps_all_warm_tokens(self):
        eager = self.runtime.generate("ab", max_new_tokens=5, use_graph=False)
        graph = self.runtime.generate("ab", max_new_tokens=5, use_graph=True)
        self.assertEqual(len(eager.token_ids), 5)
        self.assertEqual(len(graph.token_ids), 5)
        self.assertEqual(graph.token_ids, eager.token_ids)

    def test_graph_requests_up_to_warmup_need_no_capture(self):
        for count in (1, 3, 4):
            with self.subTest(count=count):
                eager = self.runtime.generate("ab", max_new_tokens=count,
                                              use_graph=False)
                graph = self.runtime.generate("ab", max_new_tokens=count,
                                              use_graph=True)
                self.assertEqual(len(graph.token_ids), count)
                self.assertEqual(graph.token_ids, eager.token_ids)

    def test_consecutive_graph_runs_with_different_prompts(self):
        self.runtime.generate("ab", max_new_tokens=5, use_graph=True)
        graph = self.runtime.generate("cd", max_new_tokens=5, use_graph=True)
        eager = self.runtime.generate("cd", max_new_tokens=5, use_graph=False)
        self.assertEqual(len(graph.token_ids), 5)
        self.assertEqual(graph.token_ids, eager.token_ids)

    def test_graph_path_with_temperature_returns_valid_tokens(self):
        # Selection runs outside the captured graph, so sampling coexists
        # with replay; only in-range, right-count output is guaranteed.
        torch.manual_seed(7)
        result = self.runtime.generate("ab", max_new_tokens=4,
                                       use_graph=True, temperature=0.9)
        self.assertEqual(len(result.token_ids), 4)
        self.assertTrue(all(0 <= t < self.model.config.vocab_size
                            for t in result.token_ids))


if __name__ == "__main__":
    unittest.main()
