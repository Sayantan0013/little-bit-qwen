"""Opt-in real-checkpoint generation checks for QwenRuntime.

Runs only with CUDA and ``QWEN1BIT_TEST_MODEL`` pointing at a local
LittleBit Qwen3 checkpoint directory; otherwise every test skips cleanly.
The model is loaded once per class because loading is the expensive part.
"""
import os
import unittest
from pathlib import Path

import torch

from qwen1bit.runtime import QwenRuntime

CUDA = torch.cuda.is_available()
MODEL_PATH = os.environ.get("QWEN1BIT_TEST_MODEL")
LITTLEBIT_REPO = Path(os.environ.get("QWEN1BIT_TEST_LITTLEBIT_REPO",
                                     "/home/neo/Projects/LittleBit"))

_BASE_PROMPT_TEXT = ("The little bit qwen runtime decodes word pairs "
                     "quickly through resident packed weights today")


@unittest.skipUnless(CUDA and MODEL_PATH,
                     "requires CUDA and QWEN1BIT_TEST_MODEL")
class RealCheckpointGenerationTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.runtime = QwenRuntime.from_pretrained(
            MODEL_PATH, littlebit_repo=LITTLEBIT_REPO)

    def prompt(self, offset=0):
        """Same ~24-token prompt on every call; offset shifts the text."""
        tok = self.runtime.tokenizer
        ids = tok(_BASE_PROMPT_TEXT).input_ids[:24]
        if offset:
            ids = [i + offset for i in ids]
        return tok.decode(ids)

    def test_eager_and_graph_return_identical_tokens(self):
        prompt = self.prompt()
        eager = self.runtime.generate(prompt, max_new_tokens=16,
                                      use_graph=False)
        graph = self.runtime.generate(prompt, max_new_tokens=16,
                                      use_graph=True)
        self.assertEqual(graph.token_ids, eager.token_ids)
        self.assertEqual(graph.text, eager.text)

    def test_graph_requests_shorter_than_warmup(self):
        prompt = self.prompt()
        for count in (1, 3):
            with self.subTest(count=count):
                graph = self.runtime.generate(prompt, max_new_tokens=count,
                                              use_graph=True)
                eager = self.runtime.generate(prompt, max_new_tokens=count,
                                              use_graph=False)
                self.assertEqual(graph.token_ids, eager.token_ids)
                self.assertLessEqual(len(graph.token_ids), count)
                self.assertGreaterEqual(len(graph.token_ids), 1)

    def test_consecutive_graph_runs_different_prompts(self):
        first = self.runtime.generate(self.prompt(), max_new_tokens=8,
                                      use_graph=True)
        second = self.runtime.generate(self.prompt(offset=1), max_new_tokens=8,
                                       use_graph=True)
        reference = self.runtime.generate(self.prompt(offset=1),
                                          max_new_tokens=8, use_graph=False)
        self.assertEqual(second.token_ids, reference.token_ids)
        self.assertGreaterEqual(len(first.token_ids), 1)


if __name__ == "__main__":
    unittest.main()
