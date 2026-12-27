"""Ordered FP32 softmax with partial and complete vector tiles."""
import numpy as np
import pytest
from _helpers import capability


@pytest.mark.cuda
@pytest.mark.parametrize("length", [8192, 8196, 9824, 16384])
def test_ordered_long_softmax(monkeypatch, length):
    import jittor as jt
    from jittor.backends.cuda.kernels.nn.softmax_cuda import softmax_v1
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_LONG_SOFTMAX", "1")
    x = np.random.RandomState(length).standard_normal((3, length)).astype(np.float32)
    x[0, ::7] = -np.inf
    x[1] = 0
    x[2, -1] = 1000
    expected = np.exp(x.astype(np.float64) - x.max(-1, keepdims=True))
    expected /= expected.sum(-1, keepdims=True)
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        y = softmax_v1(jt.array(x))
        y.sync()
        assert y.location() == "device"
        np.testing.assert_allclose(y.numpy(), expected.astype(np.float32), rtol=2e-6, atol=0)
    assert initial == jt.core.backend_fallback_count()
