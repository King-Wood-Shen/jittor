"""Check transposed BF16 products on CUDA without relying on random tolerances."""
import numpy as np
import jittor as jt


def test_single_matrix_transpose_linear_cuda():
    assert jt.flags.use_cuda
    with jt.no_grad():
        weight = jt.array(np.arange(15, dtype='float32').reshape(3, 5)).bfloat16()
        for shape in [(5, 7), (1, 5, 7), (1, 1, 5, 7), (2, 5, 7)]:
            values = np.arange(np.prod(shape), dtype='float32').reshape(shape) % 4
            axes = list(range(len(shape)))
            axes[-2], axes[-1] = axes[-1], axes[-2]
            x = jt.array(values).bfloat16().transpose(axes)
            expected = values.transpose(axes) @ np.arange(15, dtype='float32').reshape(3, 5).T
            for inp in (x, x.contiguous()):
                result = jt.nn.linear(inp, weight)
                assert result.is_cuda
                np.testing.assert_array_equal(result.float32().numpy(), expected)
