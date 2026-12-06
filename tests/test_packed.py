import unittest
from types import SimpleNamespace

import torch

from qwen1bit.kernels.packed import word_decode, word_pair_decode
from qwen1bit.packing import pack_signs, unpack_signs

CUDA = torch.cuda.is_available()
LIMIT = 2e-2


def _signs(shape, generator):
    return torch.randint(0, 2, shape, generator=generator, dtype=torch.int8) * 2 - 1


def _scales(shape, generator, low=0.75, high=1.25):
    values = torch.rand(shape, generator=generator) * (high - low) + low
    return values.to(torch.bfloat16).cuda()


def make_module(*, in_cols, rank, out_features, residual, bias, seed):
    generator = torch.Generator().manual_seed(seed)
    module = SimpleNamespace(
        _fcols={"V": in_cols, "U": rank},
        out_features=out_features,
        residual=residual,
        V_bits=pack_signs(_signs((rank, in_cols), generator)).cuda(),
        U_bits=pack_signs(_signs((out_features, rank), generator)).cuda(),
        v2=_scales(in_cols, generator),
        v1=_scales(rank, generator),
        u2=_scales(rank, generator),
        u1=_scales(out_features, generator),
        bias=None,
        _h=torch.empty(rank, dtype=torch.bfloat16, device="cuda"),
        _y=torch.empty(out_features, dtype=torch.bfloat16, device="cuda"),
    )
    module._s_vu = module.v1 * module.u2
    if bias:
        module.bias = (
            (torch.rand(out_features, generator=generator) - 0.5) * 0.4
        ).to(torch.bfloat16).cuda()
    if residual:
        module.V_R_bits = pack_signs(_signs((rank, in_cols), generator)).cuda()
        module.U_R_bits = pack_signs(
            _signs((out_features, rank), generator)
        ).cuda()
        module.v2_R = _scales(in_cols, generator, 0.5, 1.0)
        module.v1_R = _scales(rank, generator)
        module.u2_R = _scales(rank, generator, 0.5, 1.0)
        module.u1_R = _scales(out_features, generator)
        module._s_vu_R = module.v1_R * module.u2_R
        module._yR = torch.empty(out_features, dtype=torch.bfloat16, device="cuda")
    return module


def packed_tensors(module):
    names = ("V_bits", "U_bits", "V_R_bits", "U_R_bits")
    return {
        name: getattr(module, name).clone()
        for name in names
        if getattr(module, name, None) is not None
    }


def reference(module, xf):
    """Unpacked LittleBit equations for the main and residual factor pairs."""
    in_cols, rank = module._fcols["V"], module._fcols["U"]
    v = unpack_signs(module.V_bits, in_cols).float()
    u = unpack_signs(module.U_bits, rank).float()
    h = ((xf.float() * module.v2.float()) @ v.t()) * (
        module.v1.float() * module.u2.float()
    )
    y = (h @ u.t()) * module.u1.float()
    h_r = None
    if module.residual:
        v_r = unpack_signs(module.V_R_bits, in_cols).float()
        u_r = unpack_signs(module.U_R_bits, rank).float()
        h_r = ((xf.float() * module.v2_R.float()) @ v_r.t()) * (
            module.v1_R.float() * module.u2_R.float()
        )
        y = y + (h_r @ u_r.t()) * module.u1_R.float()
    if module.bias is not None:
        y = y + module.bias.float()
    return h, h_r, y


@unittest.skipUnless(CUDA, "CUDA is required for the packed decode kernels")
class PackedDecodeTest(unittest.TestCase):
    def assertClose(self, actual, expected, label):
        actual = actual.float()
        expected = expected.float()
        error = (actual - expected).abs().max() / expected.abs().max().clamp_min(1e-6)
        self.assertLess(
            error.item(),
            LIMIT,
            f"{label}: normalized max relative error {error.item():.6f}",
        )

    def random_x(self, in_cols, seed):
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(in_cols, generator=generator).to(torch.bfloat16).cuda()

    def check_module(self, module, xf, *, pair):
        expected_h, expected_h_r, expected_y = reference(module, xf)
        actual = word_pair_decode(module, xf) if pair else word_decode(module, xf)
        target = module._yR if module.residual else module._y
        self.assertIs(actual, target)
        self.assertClose(actual, expected_y, "Y")
        if module.residual and pair:
            self.assertClose(module._h, expected_h, "H")
            self.assertClose(module._h2, expected_h_r, "H_R")

    def test_non_residual_fallback_with_and_without_bias(self):
        for bias in (False, True):
            with self.subTest(bias=bias):
                module = make_module(
                    in_cols=70,
                    rank=35,
                    out_features=47,
                    residual=False,
                    bias=bias,
                    seed=1 + int(bias),
                )
                self.check_module(module, self.random_x(70, 10 + int(bias)), pair=False)

    def test_residual_fused_epilogue_with_and_without_bias(self):
        for bias in (False, True):
            with self.subTest(bias=bias):
                module = make_module(
                    in_cols=70,
                    rank=35,
                    out_features=47,
                    residual=True,
                    bias=bias,
                    seed=3 + int(bias),
                )
                self.assertFalse(hasattr(module, "_h2"))
                self.check_module(module, self.random_x(70, 20 + int(bias)), pair=True)
                self.assertEqual(module._h2.shape, module._h.shape)

    def test_residual_word_decode_keeps_final_only_bias(self):
        module = make_module(
            in_cols=70,
            rank=35,
            out_features=47,
            residual=True,
            bias=True,
            seed=5,
        )
        self.check_module(module, self.random_x(70, 25), pair=False)

    def test_real_rank_pair_tuned_shapes(self):
        cases = (
            (4096, 208, 1024),
            (4096, 544, 4096),
            (12288, 824, 12288),
        )
        for index, (in_cols, rank, out_features) in enumerate(cases):
            with self.subTest(in_cols=in_cols, rank=rank, out_features=out_features):
                module = make_module(
                    in_cols=in_cols,
                    rank=rank,
                    out_features=out_features,
                    residual=True,
                    bias=False,
                    seed=30 + index,
                )
                self.check_module(module, self.random_x(in_cols, 40 + index), pair=True)

    def test_real_rank_word_tuned_shapes(self):
        cases = (
            (4096, 208, 1024),
            (4096, 544, 4096),
            (4096, 824, 4096),
        )
        for index, (in_cols, rank, out_features) in enumerate(cases):
            with self.subTest(in_cols=in_cols, rank=rank, out_features=out_features):
                module = make_module(
                    in_cols=in_cols,
                    rank=rank,
                    out_features=out_features,
                    residual=False,
                    bias=False,
                    seed=50 + index,
                )
                self.check_module(module, self.random_x(in_cols, 60 + index), pair=False)

    def test_word_pair_decode_delegates_without_residual(self):
        module = make_module(
            in_cols=70,
            rank=35,
            out_features=47,
            residual=False,
            bias=True,
            seed=70,
        )
        xf = self.random_x(70, 71)
        expected = reference(module, xf)[2]
        actual = word_pair_decode(module, xf)
        self.assertIs(actual, module._y)
        self.assertClose(actual, expected, "delegated Y")

    def test_repeated_calls_keep_weights_and_return_independent_outputs(self):
        for pair in (False, True):
            with self.subTest(pair=pair):
                module = make_module(
                    in_cols=70,
                    rank=35,
                    out_features=47,
                    residual=pair,
                    bias=True,
                    seed=80 + int(pair),
                )
                decode = word_pair_decode if pair else word_decode
                first_x = self.random_x(70, 90 + int(pair))
                second_x = self.random_x(70, 95 + int(pair))

                expected_first = reference(module, first_x)[2]
                first = decode(module, first_x).clone()
                before = packed_tensors(module)

                expected_second = reference(module, second_x)[2]
                second = decode(module, second_x).clone()

                self.assertClose(first, expected_first, "first call")
                self.assertClose(second, expected_second, "second call")
                for name, tensor in packed_tensors(module).items():
                    self.assertTrue(torch.equal(tensor, before[name]), name)
                self.assertGreater((second.float() - first.float()).abs().max().item(), 1e-3)


if __name__ == "__main__":
    unittest.main()
