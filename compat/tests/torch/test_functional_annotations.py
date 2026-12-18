"""Runtime names used by model modules importing torch.nn.functional."""
import unittest


class TestFunctionalAnnotations(unittest.TestCase):
    def test_functional_dtype_annotation_export(self):
        namespace = {}
        exec("from torch.nn.functional import *", namespace)
        self.assertIs(namespace["DType"], int)

    def test_functional_list_annotation_export(self):
        from typing import List
        import torch
        namespace = {"Tensor": torch.Tensor}
        exec("from torch.nn.functional import *", namespace)
        self.assertIs(namespace["List"], List)
        self.assertEqual(eval("List[Tensor]", namespace), List[torch.Tensor])
