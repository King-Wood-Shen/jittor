"""LayerNorm construction dtype must match Torch before checkpoint loading."""
from _helpers import capability as _test_capability
import unittest
import numpy as np
import torch
import jittor as jt


class _LayerNormConstruction:
    device = "cpu"
    use_cuda = 0

    def setUp(self):
        self.original_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)

    def tearDown(self):
        torch.set_default_dtype(self.original_dtype)

    def test_default_dtype_and_independent_forward(self):
        data = np.array([[-4, -2, 0, 2, 4], [1, 2, 4, 8, 16]], dtype="float32")
        ref = data.astype("float64")
        ref = (ref - ref.mean(-1, keepdims=True)) / np.sqrt(ref.var(-1, keepdims=True) + 1e-5)
        with jt.flag_scope(use_cuda=self.use_cuda), torch.device(self.device):
            layer = torch.nn.LayerNorm(5)
            self.assertEqual(layer.weight.dtype, torch.bfloat16)
            self.assertEqual(layer.bias.dtype, torch.bfloat16)
            self.assertEqual(str(layer.weight.device), self.device + (":0" if self.device == "cuda" else ""))
            out = layer(torch.tensor(data, dtype=torch.bfloat16, device=self.device))
            self.assertEqual(out.dtype, torch.bfloat16)
            np.testing.assert_allclose(out.detach().float().cpu().numpy(), ref, atol=0.02, rtol=0.02)

    def test_explicit_dtype_overrides_default(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            for dtype in (torch.float32, torch.float64):
                with self.subTest(dtype=dtype):
                    layer = torch.nn.LayerNorm(5, device=self.device, dtype=dtype)
                    self.assertEqual(layer.weight.dtype, dtype)
                    self.assertEqual(layer.bias.dtype, dtype)
                    self.assertEqual(str(layer.weight.device), self.device + (":0" if self.device == "cuda" else ""))

    def test_checkpoint_copy_keeps_bf16_parameters(self):
        with jt.flag_scope(use_cuda=self.use_cuda), torch.device(self.device):
            layer = torch.nn.LayerNorm(5)
            weight = np.array([0.5, 1, 1.5, 2, 2.5], dtype="float32")
            bias = np.array([-0.25, 0, 0.25, 0.5, 0.75], dtype="float32")
            layer.load_state_dict({"weight": torch.tensor(weight, dtype=torch.bfloat16, device=self.device),
                                   "bias": torch.tensor(bias, dtype=torch.bfloat16, device=self.device)})
            self.assertEqual(layer.weight.dtype, torch.bfloat16)
            self.assertEqual(layer.bias.dtype, torch.bfloat16)
            np.testing.assert_array_equal(layer.weight.detach().float().cpu().numpy(), weight)
            np.testing.assert_array_equal(layer.bias.detach().float().cpu().numpy(), bias)


@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled, "no CUDA")
class TestLayerNormConstructionCUDA(_LayerNormConstruction, unittest.TestCase):
    device = "cuda"
    use_cuda = 1
