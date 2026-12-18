"""CUDA checks for the public rotary interface."""
import unittest

import torch
from flash_attn.layers.rotary import apply_rotary_emb


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestRotaryLayer(unittest.TestCase):
    def test_dense_forward_and_gradient(self):
        cos = torch.tensor([[1., 1.], [0., 0.]], device="cuda")
        sin = torch.tensor([[0., 0.], [1., 1.]], device="cuda")
        for interleaved, expected, gradient in (
            (False, [-3., -4., 1., 2., 5.], [1., 1., -1., -1., 1.]),
            (True, [-2., 1., -4., 3., 5.], [1., -1., 1., -1., 1.]),
        ):
            with self.subTest(interleaved=interleaved):
                row = [1., 2., 3., 4., 5.]
                x = torch.tensor([[[row], [row]]], device="cuda", requires_grad=True)
                y = apply_rotary_emb(x, cos, sin, interleaved, False)
                y.sum().backward()
                self.assertTrue(y.is_cuda)
                self.assertEqual(y.tolist(), [[[row], [expected]]])
                self.assertEqual(x.grad.tolist(), [[[[1.] * 5], [gradient]]])

    def test_unsupported_offsets(self):
        x = torch.ones((1, 2, 1, 4), device="cuda")
        table = torch.ones((2, 2), device="cuda")
        with self.assertRaises(NotImplementedError):
            apply_rotary_emb(x, table, table, seqlen_offsets=1)
