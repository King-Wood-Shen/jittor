
from _helpers import capability as _test_capability
import unittest

import jittor as jt

from _helpers.operator_where_cases import WhereOpCases


class TestWhereOp(WhereOpCases, unittest.TestCase):
    __test__ = True


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
class TestWhereOpCuda(WhereOpCases, unittest.TestCase):
    __test__ = True

    @classmethod
    def setUpClass(cls):
        from _helpers.runtime_policy import fixture_stack
        _test_policy_stack = fixture_stack(cls, class_scope=True)
        try:
            cls._previous_use_cuda = jt.introspection.policy.runtime.use_cuda
            _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=1))
        except BaseException:
            _test_policy_stack.close()
            raise

    @classmethod
    def tearDownClass(cls):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            jt.sync_all()
            _test_policy_stack.enter_context(jt.runtime.scope(use_cuda=cls._previous_use_cuda))


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
class TestWhereOpCub(TestWhereOpCuda):
    def setUp(self):
        self.where = jt.compile_extern.cub_ops.cub_where

    def test_image_mask_preserves_order_and_index_width(self):
        import numpy as np
        from jittor._runtime.dispatch import dispatch_context

        image_mask = np.zeros((1, 1320), dtype=np.bool_)
        image_mask[:, 30:1310] = True
        for mask in (image_mask, np.zeros_like(image_mask),
                     np.ones_like(image_mask), np.eye(3, 5, dtype=np.bool_)):
            for dtype in ("int32", "int64"):
                with self.subTest(shape=mask.shape, count=int(mask.sum()), dtype=dtype):
                    outputs = self.where(jt.array(mask), dtype)
                    for actual, expected in zip(outputs, np.where(mask)):
                        actual.sync()
                        self.assertEqual(dispatch_context(actual).backend, "cuda")
                        self.assertEqual(str(actual.dtype), dtype)
                        np.testing.assert_array_equal(actual.clone().numpy(), expected)

    def test_numeric_nonzero_flags_include_nan(self):
        import numpy as np

        values = np.array([[0.0, -0.0, -2.0], [np.nan, np.inf, 0.0]], dtype=np.float32)
        outputs = self.where(jt.array(values), "int64")
        for actual, expected in zip(outputs, np.where(values)):
            np.testing.assert_array_equal(actual.clone().numpy(), expected)


if __name__ == "__main__":
    unittest.main()
