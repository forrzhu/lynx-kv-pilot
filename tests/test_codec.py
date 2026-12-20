"""Small numerical checks for the pilot codec; no model download required."""

import pathlib
import sys
import unittest

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from codec import decode_cache, decode_tensor, encode_cache, encode_tensor, split_indices, unsplit_indices


class CodecTests(unittest.TestCase):
    def test_all_indices_and_both_signs_round_trip(self):
        indices = torch.arange(128).repeat(2)
        signs = torch.cat([torch.ones(128), -torch.ones(128)])
        anchor, residual = split_indices(indices, signs)
        restored_sign, restored_indices = unsplit_indices(anchor, residual)
        self.assertTrue(torch.equal(indices, restored_indices))
        self.assertTrue(torch.equal(signs, restored_sign))
        self.assertEqual(int(anchor.min()), -9)
        self.assertEqual(int(anchor.max()), 8)
        self.assertEqual(int(residual.min()), -8)
        self.assertEqual(int(residual.max()), 7)
        self.assertEqual(int(anchor[121]), 8)
        self.assertEqual(int(residual[121]), 7)
        self.assertEqual(int(anchor[127]), 8)
        self.assertEqual(int(residual[127]), 1)

    def test_negative_zero_keeps_sign(self):
        anchor, residual = split_indices(torch.tensor([0, 0]), torch.tensor([1, -1]))
        self.assertEqual(anchor.tolist(), [0, -1])
        sign, magnitude = unsplit_indices(anchor, residual)
        self.assertEqual(sign.tolist(), [1, -1])
        self.assertEqual(magnitude.tolist(), [0, 0])

    def test_centering_preserves_negative_residuals(self):
        x = torch.linspace(-4, 7, 64).reshape(1, 1, 64, 1)
        enc = encode_tensor(x)
        self.assertTrue(bool((enc.anchor < 0).any()))
        target = decode_tensor(enc, full=True)
        self.assertLess(float((target - x).abs().max()), 0.08)
        self.assertTrue(bool((target < 0).any()))

    def test_masked_tail_uses_actual_statistics(self):
        x = torch.tensor([10., 12., 14.]).reshape(1, 1, 3, 1)
        enc = encode_tensor(x)
        self.assertEqual(float(enc.gamma_min[0, 0, 0]), 10.)
        self.assertEqual(float(enc.gamma_scale[0, 0, 0]), 4.)
        self.assertAlmostEqual(float(enc.mu[0, 0, 0, 0]), 0.5, places=6)
        target = decode_tensor(enc, full=True)
        self.assertEqual(tuple(target.shape), tuple(x.shape))
        self.assertTrue(torch.allclose(target, x, atol=1e-5, rtol=0))

    def test_constant_channel_and_source_dtype(self):
        x = torch.full((2, 2, 257, 3), -3.5, dtype=torch.float16)
        enc = encode_tensor(x)
        for full in (False, True):
            target = decode_tensor(enc, full)
            self.assertEqual(target.dtype, x.dtype)
            self.assertTrue(torch.equal(target, x))

    def test_same_streams_and_independent_decodes(self):
        torch.manual_seed(17)
        x = torch.randn(1, 2, 2047, 4)
        source = x.clone()
        enc = encode_cache(((x, x.clone()),))
        coarse = decode_cache(enc, full=False)
        target = decode_cache(enc, full=True)
        another_target = decode_cache(enc, full=True)
        self.assertTrue(torch.equal(x, source))
        self.assertTrue(torch.equal(target[0][0], another_target[0][0]))
        self.assertNotEqual(target[0][0].data_ptr(), another_target[0][0].data_ptr())
        self.assertNotEqual(target[0][0].data_ptr(), coarse[0][0].data_ptr())
        self.assertLess(float((target[0][0] - x).square().mean()), float((coarse[0][0] - x).square().mean()))
        target[0][0].zero_()
        self.assertFalse(torch.equal(target[0][0], another_target[0][0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
