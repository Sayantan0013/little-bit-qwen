"""Greedy or temperature-sampled eager/CUDA-graph generation for packed Qwen3.

``QwenRuntime`` owns a tokenizer and an already-loaded model. ``generate``
prefills the prompt once (the first generated token comes from the last
prompt position's logits), then decodes token by token. Token selection is
argmax at ``temperature=0`` (default) or multinomial sampling over
``softmax(logits / temperature)``; selection runs outside any captured
graph, so sampling and replay coexist. With ``use_graph``
the loop warms at most ``GRAPH_WARM_STEPS`` genuine eager steps — those
tokens are part of the returned sequence — captures one whole-step CUDA
graph, and replays it until the EOS or the token limit. Unlike the Micella
benchmark this runtime returns EVERY generated token: no warm-up slicing.

Each call builds its own ``StaticCache`` sized
``prompt_length + max_new_tokens + 8`` so eager and graph runs of the same
request are position-aligned by construction.
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import StaticCache

DEFAULT_MODEL = "LittleBitLLM/littlebit-qwen3-8b-0.55bpw"
GRAPH_WARM_STEPS = 3
CACHE_MARGIN = 8


@dataclass(frozen=True)
class GenerationResult:
    text: str
    token_ids: tuple[int, ...]
    decode_seconds: float


def _littlebit_import_root(littlebit_repo):
    """Validate and insert the LittleBit import root (util before modules)."""
    root = Path(littlebit_repo).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(
            f"LittleBit repository not found at {root}; pass littlebit_repo="
            "pointing at a LittleBit checkout that contains quantization/"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import quantization.utils.quant_util  # noqa: F401,E402 (import cycle)


class QwenRuntime:
    """Owns tokenizer+model and implements the binding generation contract."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @classmethod
    def from_pretrained(cls, model_path=DEFAULT_MODEL,
                        littlebit_repo=Path("../LittleBit"),
                        device="cuda"):
        _littlebit_import_root(littlebit_repo)
        from quantization.hub import LittleBitModel
        from transformers import AutoTokenizer

        from .packed_model import pack_model, patch_model

        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("device='cuda' requested but CUDA is unavailable")

        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model = LittleBitModel.from_pretrained(str(model_path),
                                               torch_dtype=torch.bfloat16,
                                               device="cpu")
        pack_model(model)   # pack on CPU, before any CUDA transfer
        model.to(device)
        patch_model(model)  # norm/RoPE/LM-head + attention patches after
        model.eval()
        model.config.use_cache = True
        return cls(model, tokenizer)

    # ------------------------------------------------------------------ load

    def _device(self):
        try:
            return next(self.model.parameters()).device
        except (AttributeError, StopIteration, TypeError):
            return getattr(self.model, "device", torch.device("cpu"))

    def _dtype(self):
        try:
            return next(self.model.parameters()).dtype
        except (AttributeError, StopIteration, TypeError):
            return getattr(self.model, "dtype", torch.bfloat16)

    def _eos_ids(self):
        raw = getattr(self.tokenizer, "eos_token_id", None)
        if raw is None:
            return frozenset()
        if isinstance(raw, (list, tuple, set)):
            return frozenset(int(t) for t in raw)
        return frozenset({int(raw)})

    # --------------------------------------------------------------- generate

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=64, use_graph=True,
                 temperature=0.0):
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
        if not temperature >= 0:  # also rejects NaN
            raise ValueError(f"temperature must be >= 0, got {temperature}")
        prompt_ids = list(self.tokenizer(prompt).input_ids)
        if not prompt_ids:
            raise ValueError("prompt tokenized to zero tokens")

        device = self._device()
        if use_graph and device.type != "cuda":
            raise ValueError(
                "use_graph=True requires the model on CUDA; move the model "
                "to a CUDA device or pass use_graph=False"
            )

        n = len(prompt_ids)
        cache = StaticCache(config=self.model.config, max_batch_size=1,
                            max_cache_len=n + max_new_tokens + CACHE_MARGIN,
                            device=device, dtype=self._dtype())
        eos_ids = self._eos_ids()

        # Prefill positions 0..n-1; logits_to_keep=1 keeps the M=1 Triton
        # LM-head from ever seeing the flattened prompt.
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = self.model(input_ids, cache_position=torch.arange(n, device=device),
                         past_key_values=cache, use_cache=True, logits_to_keep=1)
        tokens = [self._pick(out.logits[:, -1], temperature)]

        self._sync(device)
        t0 = time.perf_counter()
        remaining = max_new_tokens - len(tokens)
        if remaining > 0 and tokens[-1] not in eos_ids:
            tok_buf = torch.tensor([[tokens[-1]]], dtype=torch.long, device=device)
            pos_buf = torch.tensor([n], dtype=torch.long, device=device)
            step = lambda: self.model(tok_buf, cache_position=pos_buf,
                                      past_key_values=cache, use_cache=True)
            if use_graph:
                self._decode_graph(step, tok_buf, pos_buf, tokens,
                                   remaining, eos_ids, temperature)
            else:
                self._decode_eager(step, tok_buf, pos_buf, tokens,
                                   remaining, eos_ids, temperature)
        self._sync(device)
        decode_seconds = time.perf_counter() - t0

        return GenerationResult(text=self.tokenizer.decode(tokens),
                                token_ids=tuple(tokens),
                                decode_seconds=decode_seconds)

    # ------------------------------------------------------------------ loops

    @staticmethod
    def _pick(logits_row, temperature):
        """Next token from one position's logits: argmax when greedy."""
        if temperature <= 0:
            return int(logits_row.argmax())
        probs = torch.softmax(logits_row.float() / temperature, dim=-1)
        return int(torch.multinomial(probs, num_samples=1))

    @staticmethod
    def _advance(tokens, tok_buf, pos_buf, out, eos_ids, temperature):
        """Pick the step's token; append and buffer-fill only if continuing."""
        token = QwenRuntime._pick(out.logits[:, -1], temperature)
        tokens.append(token)
        if token in eos_ids:
            return False  # EOS is returned but never forwarded again
        tok_buf.fill_(token)
        pos_buf.add_(1)
        return True

    def _decode_eager(self, step, tok_buf, pos_buf, tokens, remaining,
                      eos_ids, temperature):
        for _ in range(remaining):
            if not self._advance(tokens, tok_buf, pos_buf, step(), eos_ids,
                                 temperature):
                return

    def _decode_graph(self, step, tok_buf, pos_buf, tokens, remaining,
                      eos_ids, temperature):
        target = len(tokens) + remaining
        # Genuine eager warm steps: real tokens, real KV slots, Triton warm.
        for _ in range(min(GRAPH_WARM_STEPS, remaining)):
            if not self._advance(tokens, tok_buf, pos_buf, step(), eos_ids,
                                 temperature):
                return
        if len(tokens) >= target:
            return  # limit reached during warm-up: nothing left to capture

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):  # forward only: no fills inside capture
            captured = step()
        while len(tokens) < target:
            graph.replay()
            # Selection stays eager (outside the graph), so temperature
            # sampling draws fresh randomness every replay.
            if not self._advance(tokens, tok_buf, pos_buf, captured, eos_ids,
                                 temperature):
                return

    @staticmethod
    def _sync(device):
        if device.type == "cuda":
            torch.cuda.synchronize()
