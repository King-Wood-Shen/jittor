"""CUDA autocast normalization on contiguous BF16 rows."""
import unittest

import numpy as np
import torch
import torch.nn.functional as F


def norm_reference(x):
    # FP32 products are exact for the small BF16 inputs in this test.
    lanes = np.zeros((8, 64, 4), dtype=np.float32)
    products = (x * x).reshape(8, 4, 64, 4)
    for tile in range(4):
        lanes += products[:, tile]
    sums = lanes[..., 0].copy()
    for component in range(1, 4):
        sums += lanes[..., component]
    while sums.shape[1] > 1:
        left, right = np.split(sums, 2, axis=1)
        sums = left + right
    return x / np.sqrt(sums)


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
