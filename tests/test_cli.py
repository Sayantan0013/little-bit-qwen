"""CLI wiring tests: argument handling, stream discipline, no model load.

``QwenRuntime.from_pretrained`` is replaced by a scripted double that
mirrors the real runtime (generate decodes through its tokenizer), so these
tests pin the CLI contract without torch model weights.
"""
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from qwen1bit.cli import main
from qwen1bit.runtime import DEFAULT_MODEL, GenerationResult, QwenRuntime


class FakeTokenizer:
    eos_token_id = 151645

    def decode(self, ids, **kwargs):
        return " ".join(f"t{i}" for i in ids)


class FakeRuntime:
    """Mirrors QwenRuntime: text is the decode of the generated ids."""

    def __init__(self, token_ids, decode_seconds=0.5, error=None):
        self.tokenizer = FakeTokenizer()
        self.token_ids = tuple(token_ids)
        self.decode_seconds = decode_seconds
        self.error = error
        self.calls = []

    def generate(self, prompt, max_new_tokens=64, use_graph=True,
                 temperature=0.0):
        self.calls.append({"prompt": prompt,
                           "max_new_tokens": max_new_tokens,
                           "use_graph": use_graph,
                           "temperature": temperature})
        if self.error is not None:
            raise self.error
        return GenerationResult(text=self.tokenizer.decode(self.token_ids),
                                token_ids=self.token_ids,
                                decode_seconds=self.decode_seconds)


class CliTest(unittest.TestCase):

    def run_main(self, argv, fake):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(QwenRuntime, "from_pretrained",
                               return_value=fake) as loaded:
            with redirect_stdout(out), redirect_stderr(err):
                code = main(argv)
        return code, out.getvalue(), err.getvalue(), loaded

    @staticmethod
    def load_kwargs(loaded):
        args, kwargs = loaded.call_args
        assert args == (), f"positional args not expected: {args}"
        return kwargs

    def test_no_args_reports_usage_on_stderr_and_fails(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main([])
        self.assertNotEqual(code, 0)
        self.assertIn("usage:", err.getvalue())
        self.assertIn("--prompt", err.getvalue())
        self.assertEqual(out.getvalue(), "")

    def test_happy_path_streams_text_and_timing(self):
        fake = FakeRuntime((10, 11, 12), decode_seconds=0.25)
        code, out, err, loaded = self.run_main(
            ["--littlebit-repo", "/abs/littlebit", "--prompt", "hi",
             "--new-tokens", "3"], fake)
        self.assertEqual(code, 0)
        self.assertEqual(
            self.load_kwargs(loaded),
            {"model_path": DEFAULT_MODEL,
             "littlebit_repo": Path("/abs/littlebit")})
        self.assertEqual(fake.calls,
                         [{"prompt": "hi", "max_new_tokens": 3,
                           "use_graph": True, "temperature": 0.0}])
        self.assertEqual(out, "t10 t11 t12\n")
        self.assertEqual(err, "decode 0.25s (8.0 tok/s)\n")

    def test_model_option_and_default_new_tokens(self):
        fake = FakeRuntime(range(64), decode_seconds=8.0)
        code, out, err, loaded = self.run_main(
            ["--model", "some/other", "--prompt", "p"], fake)
        self.assertEqual(code, 0)
        kwargs = self.load_kwargs(loaded)
        self.assertEqual(kwargs["model_path"], "some/other")
        self.assertEqual(fake.calls[0]["max_new_tokens"], 64)
        self.assertEqual(err, "decode 8.00s (7.9 tok/s)\n")

    def test_eager_flag_forwards_use_graph_false(self):
        fake = FakeRuntime((1, 2))
        code, out, err, loaded = self.run_main(
            ["--prompt", "hi", "--eager"], fake)
        self.assertEqual(code, 0)
        self.assertIs(fake.calls[0]["use_graph"], False)

    def test_temperature_flag_forwards_value(self):
        fake = FakeRuntime((1, 2))
        code, out, err, loaded = self.run_main(
            ["--prompt", "hi", "--temperature", "0.8"], fake)
        self.assertEqual(code, 0)
        self.assertEqual(fake.calls[0]["temperature"], 0.8)
        self.assertEqual(fake.calls[0]["use_graph"], True)

    def test_throughput_uses_decode_steps_over_wall_time(self):
        # 3 tokens = prefill-selected + 2 decode steps: 2 / 1.5s = 1.3 tok/s.
        fake = FakeRuntime((7, 8, 9), decode_seconds=1.5)
        code, out, err, loaded = self.run_main(
            ["--prompt", "hi", "--new-tokens", "3"], fake)
        self.assertEqual(code, 0)
        self.assertEqual(out, "t7 t8 t9\n")
        self.assertIn("decode 1.50s (1.3 tok/s)", err)

    def test_throughput_unavailable_without_decode_steps(self):
        fake = FakeRuntime((7,), decode_seconds=0.0)
        code, out, err, loaded = self.run_main(["--prompt", "hi"], fake)
        self.assertEqual(code, 0)
        self.assertEqual(out, "t7\n")
        self.assertIn("decode 0.00s", err)
        self.assertIn("throughput unavailable", err)

    def test_generate_errors_are_not_swallowed(self):
        fake = FakeRuntime((), error=ValueError(
            "max_new_tokens must be positive, got 0"))
        with self.assertRaises(ValueError):
            self.run_main(["--prompt", "hi", "--new-tokens", "0"], fake)

    def test_loader_chatter_never_reaches_stdout(self):
        # LittleBit's loader prints INFO lines; the CLI must keep stdout to
        # the generated text only, so load chatter is redirected to stderr.
        def chatty_from_pretrained(*args, **kwargs):
            print("INFO: loader chatter")
            return FakeRuntime((5, 6))

        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(QwenRuntime, "from_pretrained",
                               side_effect=chatty_from_pretrained):
            with redirect_stdout(out), redirect_stderr(err):
                code = main(["--prompt", "hi"])
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue(), "t5 t6\n")
        self.assertIn("loader chatter", err.getvalue())


if __name__ == "__main__":
    unittest.main()
