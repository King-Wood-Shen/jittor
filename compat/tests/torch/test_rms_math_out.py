"""Caller-owned square and mean buffers in inference."""
import unittest

import torch


class TestRmsMathOut(unittest.TestCase):
    def test_buffers(self):
        x = torch.tensor([[1., -2.], [3., -4.]])
        squares = torch.zeros_like(x)
        variance = torch.zeros((2, 1))
        with torch.no_grad():
            self.assertIs(torch.square(x, out=squares), squares)
            self.assertIs(torch.mean(squares, -1, keepdim=True, out=variance), variance)
            self.assertEqual(squares.tolist(), [[1., 4.], [9., 16.]])
            self.assertEqual(variance.tolist(), [[2.5], [12.5]])
            self.assertEqual(x.tolist(), [[1., -2.], [3., -4.]])
            self.assertIs(torch.square(x, out=x), x)
            self.assertEqual(x.tolist(), squares.tolist())

    def test_grad_guard(self):
        x = torch.tensor([[1., 2.]], requires_grad=True)
        with self.assertRaises(RuntimeError):
            torch.square(x, out=torch.zeros_like(x))
        with self.assertRaises(RuntimeError):
            torch.mean(x, -1, out=torch.zeros(1))
        self.assertTrue(torch.square(x).requires_grad)
