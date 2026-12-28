"""Matrix products on caller-owned storage during LoRA decoding."""
import unittest

import torch


class LinearBuffers(unittest.TestCase):
    def test_product_views(self):
        x = torch.tensor([[[2., 3.]]])
        w = torch.tensor([[4., 5.], [6., 7.]])
        with torch.no_grad():
            buf = torch.zeros(2, 1, 1, 2)
            out = buf[1]
            self.assertIs(torch.matmul(x, w.t(), out=out), out)
            self.assertEqual(buf.tolist(), [[[[0., 0.]]], [[[23., 33.]]]])
            self.assertEqual(torch.matmul(x, w.t(), out=None).tolist(), out.tolist())
            vector = out.view(2)
            self.assertIs(vector.addmv_(w, x.ravel(), alpha=2), vector)
            self.assertEqual(buf[1].tolist(), [[[69., 99.]]])
            self.assertIs(torch.mv(w, x.ravel(), out=vector), vector)
            self.assertEqual(buf[1].tolist(), [[[23., 33.]]])

    def test_mm_and_addmm_views(self):
        x = torch.tensor([[2., 3.], [1., 1.]])
        w = torch.tensor([[4., 5.], [6., 7.]])
        with torch.no_grad():
            buf = torch.zeros(2, 3)
            view = buf[:, :2]
            self.assertIs(torch.mm(x, w.t(), out=view), view)
            self.assertEqual(buf.tolist(), [[23., 33., 0.], [9., 13., 0.]])
            self.assertIs(view.addmm_(x, w.t(), beta=2, alpha=-1), view)
            self.assertEqual(buf.tolist(), [[23., 33., 0.], [9., 13., 0.]])
            self.assertIs(view.addmm_(x, w.t(), beta=0, alpha=2), view)
            self.assertEqual(buf.tolist(), [[46., 66., 0.], [18., 26., 0.]])

    def test_invalid_outputs(self):
        x = torch.ones(2, 2)
        with self.assertRaises(RuntimeError):
            torch.matmul(x, torch.ones(2, 2, requires_grad=True), out=x)
        with self.assertRaises(RuntimeError):
            torch.mm(x, x, out=torch.zeros(2, 2, dtype=torch.int64))
        with self.assertRaises(RuntimeError):
            torch.zeros(1).addmv_(x, torch.ones(2))
