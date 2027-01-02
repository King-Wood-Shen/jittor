"""Analytic checks for single-tile grouped attention, including an empty row."""
import numpy as np
import pytest

from _helpers import capability

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize('length', [65, 128])
def test_grouped_one_key_per_query(length):
    import jittor as jt
    if not capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA required')
    from jittor.backends.cuda.kernels.nn.masked128 import grouped
    from jittor._runtime.backend_libraries import get_library_ops
    assert get_library_ops('cublas', load=True) is not None

    def variable(x):
        return jt.array(x).to_device(0).bfloat16().start_grad()

    valid = np.eye(length, dtype=np.bool_)[None, None]
    valid[..., 0, 0] = False
    pattern = np.arange(length, dtype=np.float32)[None, None, :, None]
    offset = np.arange(1, 5, dtype=np.float32)[None, :, None, None]
    values = np.broadcast_to(pattern + offset, (1, 4, length, 128)).copy()
    mask = jt.array(valid).to_device(0).stop_grad()
    q = variable(np.zeros((1, 28, length, 128), dtype=np.float32))
    k = variable(np.zeros_like(values))
    v = variable(values)
    out = grouped(q, k, v, mask)
    dq, dk, dv = jt.grad(out.float32().sum(), [q, k, v])
    expected = values.repeat(7, axis=1)
    expected[:, :, 0] = 0
    expected_grad = np.full_like(values, 7)
    expected_grad[:, :, 0] = 0
    np.testing.assert_array_equal(out.float32().numpy(), expected)
    np.testing.assert_array_equal(dq.float32().numpy(), 0)
    np.testing.assert_array_equal(dk.float32().numpy(), 0)
    np.testing.assert_array_equal(dv.float32().numpy(), expected_grad)
