"""CUDA gradient order for six query heads per KV head."""
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class SixHeadGradient(unittest.TestCase):
    @patch.dict(os.environ, {"JITTOR_TORCH_ORDERED_HEAD_GRAD": "1"})
    def test_scale_before_grouped_sum(self):
        from jittor.nn.functional.attention import _expand_heads

        q = torch.ones((2, 12, 37, 128), device="cuda")
        key = torch.ones((2, 2, 37, 128), device="cuda", requires_grad=True)
        dy = np.random.default_rng(52).normal(size=tuple(q.shape)).astype("f4")
        scale = np.float32(128 ** -0.25)
        expanded = _expand_heads(q, key, "key") * float(scale)
        expanded.backward(torch.tensor(dy, device="cuda"))
        parts = (dy * scale).reshape(2, 2, 6, 37, 128)
        a, b, c, d, e, f = (parts[:, :, i] for i in range(6))
        expected = (((a + e) + (b + f)) + c) + d
        np.testing.assert_array_equal(key.grad.cpu().numpy(), expected)
