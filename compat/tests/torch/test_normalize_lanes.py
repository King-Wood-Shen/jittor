"""CUDA autocast normalization on contiguous BF16 rows."""
import unittest

import numpy as np
import torch
import torch.nn.functional as F


def row_sum(products):
    # FP32 products are exact for the small BF16 inputs in this test.
    lanes = np.zeros((8, 64, 4), dtype=np.float32)
    products = products.reshape(8, 4, 64, 4)
    for tile in range(4):
        lanes += products[:, tile]
    sums = lanes[..., 0].copy()
    for component in range(1, 4):
        sums += lanes[..., component]
    while sums.shape[1] > 1:
        left, right = np.split(sums, 2, axis=1)
        sums = left + right
    return sums


def norm_reference(x):
    return x / np.sqrt(row_sum(x * x))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA autocast required')
class NormalizeLanes(unittest.TestCase):
    def test_bfloat16_rows(self):
        samples = np.random.default_rng(43).normal(size=(8, 1024)).astype('f4')
        x = torch.tensor(samples, dtype=torch.bfloat16, device='cuda').requires_grad_()
        raw = x.detach().float().cpu().numpy()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y = F.normalize(x, p=2, dim=-1)
        np.testing.assert_array_equal(y.detach().float().cpu().numpy(), norm_reference(raw))
        y.sum().backward()
        self.assertEqual(x.grad.dtype, x.dtype)
        self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_clamped_row_norm_adjoint(self):
        import jittor as jt
        from jittor.compat.torch.installers.nn.functional import _ClampedRowNorm

        with jt.flag_scope(use_cuda=1, amp_reg=0):
            # A small, exactly representable squared length separates the two
            # division orders. The zero row must have a finite, zero adjoint.
            x = np.array([[3, 4], [0, 0]], dtype=np.float32)
            upstream = np.array([[7], [1]], dtype=np.float32)
            t = jt.array(x).start_grad()
            z = _ClampedRowNorm.apply(t, (t * t).sum(1, keepdims=True), 1.e-6)
            dx = jt.grad((z * jt.array(upstream)).sum(), t)
            expected = x / np.array([[5], [1.e-6]], dtype=np.float32) * upstream
            self.assertTrue(dx.is_cuda)
            np.testing.assert_array_equal(dx.numpy(), expected)

    def test_denominator_gradient_uses_rounded_quotient(self):
        import jittor as jt
        from jittor.compat.torch.installers.nn.functional import _DivideRows

        rng = np.random.default_rng(97)
        x = rng.normal(size=(8, 1024)).astype(np.float32)
        g = rng.normal(size=x.shape).astype(np.float32)
        d = np.sqrt(row_sum(x * x))
        expected = -row_sum(g * ((x / d) / d))
        with jt.flag_scope(use_cuda=1, amp_reg=0):
            a, b = jt.array(x).start_grad(), jt.array(d).start_grad()
            y = _DivideRows.apply(a, b)
            dx, dd = jt.grad((y * jt.array(g)).sum(), [a, b])
            np.testing.assert_array_equal(dx.numpy(), g / d)
            np.testing.assert_array_equal(dd.numpy(), expected)
