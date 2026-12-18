"""Runtime names used by model modules importing torch.nn.functional."""
import unittest


class TestFunctionalAnnotations(unittest.TestCase):
    def test_functional_dtype_annotation_export(self):
        namespace = {}
        exec("from torch.nn.functional import *", namespace)
        self.assertIs(namespace["DType"], int)
