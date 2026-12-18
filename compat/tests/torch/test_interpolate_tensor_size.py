import unittest

import torch
from torch.nn.functional import interpolate


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestInterpolateTensorSize(unittest.TestCase):
    def test_position_embedding(self):
        x = torch.arange(1 * 1152 * 4 * 4, device="cuda", dtype=torch.float32)
        x = x.reshape(1, 1152, 4, 4).to(torch.bfloat16)
        hw = torch.tensor([26, 46], device="cuda", dtype=torch.int64)
        opts = dict(mode="bilinear", align_corners=False)
        y = interpolate(x, size=(hw[0], hw[1]), **opts)
        self.assertEqual(tuple(y.shape), (1, 1152, 26, 46))
        self.assertEqual(y.device, x.device)
        self.assertEqual(y.dtype, x.dtype)
        self.assertTrue(torch.equal(y, interpolate(x, size=(26, 46), **opts)))

        reference = interpolate(x.float(), size=(26, 46), **opts).to(x.dtype)
        self.assertTrue(torch.equal(y, reference))

    def test_bilinear_gradient(self):
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.ones((1, 1, 2, 2), device="cuda", dtype=dtype, requires_grad=True)
            y = interpolate(x, size=(4, 4), mode="bilinear", align_corners=False)
            self.assertEqual(y.dtype, dtype)
            y.float().sum().backward()
            self.assertTrue(torch.equal(x.grad, torch.full_like(x, 4)))

    def test_invalid_sizes(self):
        x = torch.ones((1, 1, 2, 2), device="cuda")
        for size in (2.5, [2, 3]):
            with self.assertRaises(TypeError):
                interpolate(x, size=(torch.tensor(size, device="cuda"), 3))
