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


@pytest.mark.parametrize('length', (1, 7, 31, 32, 33, 128, 257, 1024, 1025, 2048, 2049))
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


@pytest.mark.parametrize('length', (1, 7, 31, 32, 33, 128, 257, 1024, 1025, 2048, 2049))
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


@pytest.mark.parametrize('length', (1, 7, 31, 32, 33, 1025, 2048, 2049))
@pytest.mark.parametrize('dtype', ('float32', 'bfloat16'))
def test_short_row_odd_batch_and_empty_outer_dimension(length, dtype):
    jt, softmax = _runtime()
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        # Odd row counts exercise partially occupied blocks/sub-warps.
        values = np.random.RandomState(431 + length).normal(0, 2, (3, length)).astype(np.float32)
        if dtype == 'bfloat16':
            values = _bf16(values)
        x = jt.array(values).cast(dtype).stop_grad()
        actual = _observe(softmax(x), dtype)
        shifted = np.exp(values.astype(np.float64) - values.max(-1, keepdims=True))
        exact = shifted / shifted.sum(-1, keepdims=True)
        expected = _bf16(exact) if dtype == 'bfloat16' else exact.astype(np.float32)
        np.testing.assert_allclose(actual, expected,
                                   rtol=8e-3 if dtype == 'bfloat16' else 2e-6,
                                   atol=1e-7)
        empty = jt.array(np.empty((0, length), np.float32)).cast(dtype).stop_grad()
        output = softmax(empty)
        output.sync()
        assert tuple(output.shape) == (0, length)
        assert str(output.dtype).replace('torch.', '') == dtype
    assert jt.core.backend_fallback_count() == initial


@pytest.mark.parametrize('dtype', ('float32', 'bfloat16'))
@pytest.mark.parametrize('log', (False, True))
@pytest.mark.parametrize('zero_all_neg_inf', (False, True))
@pytest.mark.parametrize('length', (7, 33))
def test_short_rows_do_not_swallow_nan_or_positive_infinity(dtype, log, zero_all_neg_inf, length):
    jt, softmax = _runtime()
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        values = np.full((3, length), -np.inf, np.float32)
        values[0, min(7, length - 1)] = np.nan
        values[1, min(5, length - 1)] = np.inf
        # A normal finite row verifies neighboring sub-warps are independent.
        values[2] = np.linspace(-2, 2, length)
        actual = _observe(softmax(jt.array(values).cast(dtype), log=log,
                                  zero_all_neg_inf=zero_all_neg_inf), dtype)
        assert np.isnan(actual[:2]).all()
        assert np.isfinite(actual[2]).all()
    assert jt.core.backend_fallback_count() == initial


@pytest.mark.parametrize('length', (1, 7, 31, 32, 33, 128, 257, 1024, 1025, 2048, 2049))
@pytest.mark.parametrize('log', (False, True))
def test_bfloat16_dense_cotangent_gradient_uses_fp32_opmath(length, log):
    jt, softmax = _runtime()
    initial = jt.core.backend_fallback_count()
    # Dense signed dy with a nonzero row sum distinguishes the BF16 product
    # temporary from the FP32 reduction/subtraction. dy is BF16-representable.
    seed = _bf16(np.random.RandomState(1763 + length).normal(0, 3, (4, length))
                 + np.arange(4, dtype=np.float32)[:, None] * .375)
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        x = jt.array(_input(length)).bfloat16().start_grad()
        output = softmax(x, log=log)
        stored = _observe(output).astype(np.float64)
        dy = seed.astype(np.float64)
        if log:
            reference = dy - np.exp(stored) * dy.sum(-1, keepdims=True)
        else:
            # Native forms a BF16 grad * output temporary before reduction.
            product = _bf16(stored * dy).astype(np.float64)
            reference = product - stored * product.sum(-1, keepdims=True)
        gradient = jt.grad((output.float32() * jt.array(seed)).sum(), x)
        np.testing.assert_allclose(_observe(gradient), _bf16(reference),
                                   rtol=1.6e-2, atol=1e-4)
    assert jt.core.backend_fallback_count() == initial
