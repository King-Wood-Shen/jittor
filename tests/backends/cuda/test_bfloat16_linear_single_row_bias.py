"""Strict single-row BF16 inference preserves the FP32 bias accumulator."""
import importlib

import numpy as np
import pytest
from _helpers import capability
from _helpers.runtime_policy import bf16_reduction_policy as _policy
from _helpers.precision_reference import round_bfloat16

pytestmark = pytest.mark.cuda


def _runtime():
    import jittor as jt
    from jittor._runtime.backend_libraries import get_library_ops
    if not capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime required')
    assert get_library_ops('cublas', load=True) is not None
    return jt, importlib.import_module('jittor.backends.cuda.kernels.cublas.lt_linear_cuda')


def _values(shape):
    rng = np.random.RandomState(314159)
    return tuple(round_bfloat16(rng.normal(0, .1, size).astype(np.float32))
                 for size in (shape, (896, 896), (896,)))


def _tensors(jt, values, dtype):
    result = tuple(jt.array(value).cast(dtype).to_device(0).stop_grad() for value in values)
    for value in result:
        value.sync()
        assert value.location() == 'device' and value.device_id == 0
    return result


@pytest.mark.parametrize('shape', ((1, 896), (1, 1, 896)))
@pytest.mark.parametrize('trainable_weight', (False, True))
def test_single_row_public_bias_matches_fp32_output_accumulator(shape, trainable_weight):
    jt, route = _runtime()
    values = _values(shape)
    fallback = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0), _policy(jt, 1):
        x, weight, bias = _tensors(jt, values, 'bfloat16')
        if trainable_weight:
            weight.start_grad()
        with jt.no_grad():
            expected = route._linear_bias_accumulator(x, weight, bias)
            expected.sync()
            reference = expected.float32().numpy()
            outputs = []
            for _ in range(3):
                actual = jt.nn.linear(x, weight, bias)
                actual.sync()
                assert actual.location() == 'device' and actual.device_id == 0
                assert str(actual.dtype) == 'bfloat16' and tuple(actual.shape) == shape
                assert actual.is_stop_grad()
                outputs.append(actual.float32().numpy())
            for found in outputs:
                np.testing.assert_array_equal(found, reference)
            wide = values[0].astype(np.float64) @ values[1].astype(np.float64).T + values[2]
            np.testing.assert_allclose(reference, round_bfloat16(wide), rtol=.016, atol=1e-5)
    assert jt.core.backend_fallback_count() == fallback


@pytest.mark.parametrize('rows,dtype,policy,no_grad,amp,declines', (
    (1, 'bfloat16', 1, True, 0, True),
    (2, 'bfloat16', 1, True, 0, False),
    (1, 'bfloat16', 0, True, 0, False),
    (1, 'bfloat16', 2, True, 0, False),
    (1, 'bfloat16', 1, False, 0, False),
    (1, 'bfloat16', 1, True, 64, False),
    (1, 'float16', 1, True, 0, False),
    (1, 'float32', 1, True, 0, False),
))
def test_single_row_bias_scope_keeps_other_lt_admissions(rows, dtype, policy, no_grad, amp, declines):
    jt, route = _runtime()
    values = _values((rows, 896))
    with jt.flag_scope(use_cuda=1, amp_reg=0), _policy(jt, policy):
        x, weight, bias = _tensors(jt, values, dtype)
        with jt.flag_scope(no_grad=no_grad, amp_reg=amp):
            assert route._supports(x, weight, bias, allow_grad=True) is (not declines)
