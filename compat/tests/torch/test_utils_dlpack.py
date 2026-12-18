import gc
import unittest

import numpy as np
import torch
from torch.utils.dlpack import from_dlpack, to_dlpack


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestUtilsDLPack(unittest.TestCase):
    def test_host_video_storage(self):
        frames = np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3)
        capsule = frames.__dlpack__()
        tensor = from_dlpack(capsule)
        self.assertEqual(tensor.device.type, "cpu")
        self.assertEqual(tensor.dtype, torch.uint8)
        self.assertEqual(tensor.data_ptr(), frames.ctypes.data)
        with self.assertRaises((RuntimeError, ValueError)):
            from_dlpack(capsule)
        frames[0, 0, 0, 0] = 42
        expected = frames.copy()
        del frames, capsule
        gc.collect()
        np.testing.assert_array_equal(tensor.cuda().cpu().numpy(), expected)

    def test_device_storage(self):
        source = torch.arange(8, device="cuda", dtype=torch.float32)
        tensor = from_dlpack(to_dlpack(source))
        self.assertEqual(tensor.device, source.device)
        self.assertEqual(tensor.dtype, source.dtype)
        self.assertEqual(tensor.data_ptr(), source.data_ptr())
        self.assertFalse(tensor.requires_grad)
        del source
        gc.collect()
        np.testing.assert_array_equal(tensor.cpu().numpy(), np.arange(8))
