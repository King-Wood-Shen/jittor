"""Check transposed BF16 products on CUDA without relying on random tolerances."""
import numpy as np
import jittor as jt
import pytest


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_single_matrix_transpose_linear_cuda():
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        weight = jt.array(np.arange(15, dtype='float32').reshape(3, 5)).bfloat16()
        for shape in [(5, 7), (1, 5, 7), (1, 1, 5, 7), (2, 5, 7)]:
            values = np.arange(np.prod(shape), dtype='float32').reshape(shape) % 4
            axes = list(range(len(shape)))
            axes[-2], axes[-1] = axes[-1], axes[-2]
            x = jt.array(values).bfloat16().transpose(axes)
            expected = values.transpose(axes) @ np.arange(15, dtype='float32').reshape(3, 5).T
            for inp in (x, x.contiguous()):
                result = jt.nn.linear(inp, weight)
                np.testing.assert_array_equal(result.float32().numpy(), expected)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_materialized_batch_transpose_clamp_cuda():
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        raw = np.arange(35, dtype='float32').reshape(1, 5, 7)
        # Match the compatibility layer's physical permute view. A native
        # transpose may instead create a packed copy when synchronized.
        x = jt.array(raw).bfloat16()._storage_permute(jt.NanoVector((0, 2, 1)))
        x.sync()
        assert tuple(x._storage_strides())[-2:] == (1, 7)
        result = jt.clamp(x, 2, 23)
        np.testing.assert_array_equal(result.float32().numpy(), raw.transpose(0, 2, 1).clip(2, 23))
        assert tuple(result._storage_strides())[-2:] == (1, 7)
