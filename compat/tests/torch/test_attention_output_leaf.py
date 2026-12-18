"""The MHA output projection must be freezable before model post-init."""
import unittest

import torch


class TestAttentionOutputLeaf(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_output_projection(self):
        for bias in (True, False):
            with self.subTest(bias=bias):
                layer = torch.nn.MultiheadAttention(8, 2, bias=bias)
                layer.requires_grad_(False)
                layer.cuda()
                projection = layer.out_proj
                params = list(projection.parameters())
                self.assertEqual(len(params), 1 + int(bias))
                for p in params:
                    self.assertIsInstance(p, torch.nn.Parameter)
                    self.assertTrue(p.is_cuda)
                    self.assertTrue(p.is_leaf)
                    self.assertFalse(p.requires_grad)
                layer.requires_grad_(True)
                x = torch.ones((2, 8), device="cuda")
                projection(x).sum().backward()
                for p in params:
                    self.assertTrue(p.requires_grad)
                    self.assertTrue(torch.equal(p.grad, torch.full_like(p, 2)))
                with self.assertRaises(RuntimeError):
                    (projection.weight * 2).requires_grad_(False)
