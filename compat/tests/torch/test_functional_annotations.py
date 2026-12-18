"""Runtime names used by model modules importing torch.nn.functional."""
import unittest


class TestFunctionalAnnotations(unittest.TestCase):
    def test_functional_dtype_annotation_export(self):
        namespace = {}
        exec("from torch.nn.functional import *", namespace)
        self.assertIs(namespace["DType"], int)
        import math
        self.assertIs(namespace["math"], math)
        self.assertTrue(callable(namespace["softmax"]))
        self.assertTrue(callable(namespace["linear"]))

    def test_optional_attention_mask_dtype(self):
        import torch
        import torch.nn.functional as F

        self.assertIsNone(F._none_or_dtype(None))
        for dtype in (torch.bool, torch.float32, torch.bfloat16):
            mask = torch.empty((2, 3), dtype=dtype)
            self.assertEqual(F._none_or_dtype(mask), mask.dtype)
        with self.assertRaises(RuntimeError):
            F._none_or_dtype(0)
