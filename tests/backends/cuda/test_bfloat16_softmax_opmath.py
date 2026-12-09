"""BF16 CUDA softmax uses FP32 opmath and retains BF16 storage/backward."""
import numpy as np
import pytest
from _helpers import capability as _test_capability
from _helpers.precision_reference import round_bfloat16 as _bf16

pytestmark = pytest.mark.cuda


def _runtime():
    import jittor as jt
    from jittor.backends.cuda.kernels.nn.softmax_cuda import softmax_v1
    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime required')
    return jt, softmax_v1


def _input(length):
    return _bf16(np.random.RandomState(930 + length).normal(0, 2, (4, length)))


def _observe(value, dtype='bfloat16'):
    value.sync()
    assert value.location() == 'device' and value.device_id >= 0
    assert str(value.dtype).replace('torch.', '') == dtype
    return value.float32().numpy()


@pytest.mark.parametrize('length', (1, 7, 128, 257, 1024))
@pytest.mark.parametrize('log', (False, True))
@pytest.mark.parametrize('requires_grad', (False, True))
def test_bfloat16_forward_matches_same_fp32_kernel(length, log, requires_grad):
    jt, softmax = _runtime()
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        x = jt.array(_input(length)).bfloat16()
        x.start_grad() if requires_grad else x.stop_grad()
        reference_input = jt.array(_input(length))
        reference_input.start_grad() if requires_grad else reference_input.stop_grad()
        reference_output = softmax(reference_input, log=log)
        expected = reference_output.bfloat16()
        actual = softmax(x, log=log)
        np.testing.assert_array_equal(_observe(actual), _observe(expected))
        assert x.is_stop_grad() == reference_input.is_stop_grad() == (not requires_grad)
        # Native Function output-state policy differs from Torch's. Preserve
        # the unchanged FP32 path's state with the same actual input mask.
        assert actual.is_stop_grad() == reference_output.is_stop_grad()
    assert jt.core.backend_fallback_count() == initial


@pytest.mark.parametrize('length', (1, 7, 128, 257, 1024))
@pytest.mark.parametrize('log', (False, True))
def test_bfloat16_first_gradient_uses_rounded_output(length, log):
    jt, softmax = _runtime()
    initial = jt.core.backend_fallback_count()
    # A weighted output coordinate has nonzero derivatives across the row,
    # while keeping the cotangent reduction well-conditioned. The reference
    # uses only the rounded saved output, not the kernel's intermediate math.
    seed = np.zeros((4, length), dtype=np.float32)
    seed[np.arange(4), (np.arange(4) * 17 + 3) % length] = 1 + np.arange(4) * .25
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        x = jt.array(_input(length)).bfloat16().start_grad()
        output = softmax(x, log=log)
        stored = _observe(output).astype(np.float64)
        dy = seed.astype(np.float64)
        if log:
            reference = dy - np.exp(stored) * dy.sum(-1, keepdims=True)
        else:
            reference = stored * (dy - (stored * dy).sum(-1, keepdims=True))
        gradient = jt.grad((output.float32() * jt.array(seed)).sum(), x)
        np.testing.assert_allclose(_observe(gradient), _bf16(reference),
                                   rtol=1.6e-2, atol=1e-4)
    assert jt.core.backend_fallback_count() == initial


@pytest.mark.parametrize('log', (False, True))
@pytest.mark.parametrize('zero_all_neg_inf', (False, True))
def test_bfloat16_all_negative_infinity_policy(log, zero_all_neg_inf):
    jt, softmax = _runtime()
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        x = jt.array(np.full((2, 7), -np.inf, dtype=np.float32)).bfloat16().stop_grad()
        actual = _observe(softmax(x, log=log, zero_all_neg_inf=zero_all_neg_inf))
        if zero_all_neg_inf and not log:
            np.testing.assert_array_equal(actual, np.zeros_like(actual))
        else:
            assert np.isnan(actual).all()
    assert jt.core.backend_fallback_count() == initial
