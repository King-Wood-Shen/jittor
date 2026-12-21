"""Explicit BF16 full-reduction Lt forward retains native GEMM adjoints."""
import importlib
import itertools

import numpy as np
import pytest
from _helpers import capability as _test_capability
from _helpers.runtime_policy import bf16_reduction_policy as _reduction_policy
from _helpers.precision_reference import round_bfloat16 as _bf16

pytestmark = pytest.mark.cuda
_MASKS = tuple(itertools.product((False, True), repeat=3))


def _route_runtime():
    import jittor as jt
    from jittor._runtime.backend_libraries import get_library_ops
    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime required')
    assert get_library_ops('cublas', load=True) is not None
    return jt, importlib.import_module('jittor.backends.cuda.kernels.cublas.lt_linear_cuda')


def _route_values(dyadic=False):
    rng = np.random.RandomState(1941)
    shapes = ((1, 32, 128), (128, 128), (128,))
    if dyadic:
        return tuple(rng.randint(-2, 3, shape).astype(np.float32) / 32 for shape in shapes)
    return tuple(_bf16(rng.normal(0, scale, shape))
                 for shape, scale in zip(shapes, (.7, .07, .05)))


def _route_tensors(jt, values, mask, dtype='bfloat16'):
    tensors = []
    for array, needs_grad in zip(values, mask):
        value = jt.array(array).cast(dtype).to_device(0)
        value.start_grad() if needs_grad else value.stop_grad()
        value.sync()
        assert value.location() == 'device' and value.device_id == 0
        assert value._storage_is_contiguous()
        assert str(value.dtype).replace('torch.', '') == dtype
        assert value.is_stop_grad() == (not needs_grad)
        tensors.append(value)
    return tuple(tensors)


def _route_host(value):
    value.sync()
    assert value.location() == 'device' and value.device_id == 0
    assert str(value.dtype).replace('torch.', '') == 'bfloat16'
    result = value.float32().numpy()
    assert np.isfinite(result).all()
    return result


@pytest.mark.parametrize('mask', _MASKS)
def test_full_reduction_forward_masks_and_native_first_gradients(mask):
    jt, route = _route_runtime()
    values = _route_values()
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0), _reduction_policy(jt, 1):
        inputs = _route_tensors(jt, values, mask)
        assert route._supports(*inputs) == (not any(mask))
        assert route._supports_full_reduction_bf16_backward(*inputs) == any(mask)
        actual = route.lt_linear_cuda(*inputs)
        assert actual is not None
        with jt.no_grad():
            frozen = route.lt_linear_cuda(*inputs)
        assert frozen is not None
        np.testing.assert_array_equal(_route_host(actual), _route_host(frozen))
        # An external, exactly representable cotangent makes first derivatives
        # independent of any permitted difference in the two forward GEMMs.
        if any(mask):
            cotangent = np.random.RandomState(1942).randint(-4, 5, actual.shape).astype(np.float32) / 16
            # Match the native adjoint's BF16 cotangent and final BF16
            # storage, using independent FP64 dot products/sums in between.
            dy = _bf16(cotangent).astype(np.float64)
            independent = (
                _bf16(dy @ values[1].astype(np.float64)),
                _bf16(dy.reshape((-1, 128)).T @ values[0].reshape((-1, 128)).astype(np.float64)),
                _bf16(dy.sum(tuple(range(dy.ndim - 1)))),
            )
            targets = [value for value, needed in zip(inputs, mask) if needed]
            actual_grads = jt.grad((actual.float32() * jt.array(cotangent)).sum(), targets,
                                   retain_graph=True)
            old_inputs = _route_tensors(jt, values, mask)
            old_output = route._linear_bias_accumulator(*old_inputs)
            old_targets = [value for value, needed in zip(old_inputs, mask) if needed]
            old_grads = jt.grad((old_output.float32() * jt.array(cotangent)).sum(), old_targets,
                                retain_graph=True)
            for label, new, old in zip((i for i, needed in enumerate(mask) if needed),
                                       actual_grads, old_grads):
                assert list(new.shape) == list(old.shape) == list(values[label].shape)
                np.testing.assert_allclose(_route_host(new), _route_host(old),
                                           rtol=.016, atol=1e-5, err_msg=str(label))
                np.testing.assert_allclose(_route_host(new), independent[label],
                                           rtol=.016, atol=1e-5, err_msg='independent '+str(label))
    assert jt.core.backend_fallback_count() == initial


@pytest.mark.parametrize('nonlinear', (False, True))
@pytest.mark.parametrize('first_target,second_target', ((0, 1), (1, 0)))
def test_full_reduction_linear_and_nonlinear_mixed_hvp(nonlinear, first_target, second_target):
    jt, route = _route_runtime()
    values = _route_values(dyadic=True)
    # Every exact dot product plus bias on these inputs is BF16-representable;
    # guard that prerequisite independently before comparing nonlinear HVPs.
    exact = values[0].astype(np.float64) @ values[1].astype(np.float64).T + values[2]
    np.testing.assert_array_equal(exact, _bf16(exact).astype(np.float64))
    cotangent = np.random.RandomState(1943).randint(-2, 3, exact.shape).astype(np.float32) / 16
    seed = np.random.RandomState(1944).randint(-2, 3, values[first_target].shape).astype(np.float32) / 16
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0), _reduction_policy(jt, 1):
        def evaluate(old):
            args = _route_tensors(jt, values, (True, True, True))
            output = (route._linear_bias_accumulator(*args) if old
                      else route.lt_linear_cuda(*args))
            assert output is not None
            wide = output.float32()
            loss = ((wide.sqr() if nonlinear else wide) * jt.array(cotangent)).sum()
            first = jt.grad(loss, args[first_target], retain_graph=True)
            mixed = jt.grad((first.float32() * jt.array(seed)).sum(), args[second_target],
                            retain_graph=True)
            return output, first, mixed
        current, current_first, current_mixed = evaluate(False)
        old, old_first, old_mixed = evaluate(True)
        # A changed nonlinear forward would change its cotangent and invalidate
        # this isolated backward-contract comparison: never relax this guard.
        np.testing.assert_array_equal(_route_host(current), _route_host(old))
        np.testing.assert_allclose(_route_host(current_first), _route_host(old_first),
                                   rtol=.016, atol=1e-5)
        actual, expected = _route_host(current_mixed), _route_host(old_mixed)
        assert np.any(expected != 0), 'A zero mixed derivative cannot exercise the adjoint'
        np.testing.assert_allclose(actual, expected, rtol=.016, atol=1e-5)
    assert jt.core.backend_fallback_count() == initial


@pytest.mark.parametrize('policy,dtype', ((0, 'bfloat16'), (2, 'bfloat16'),
                                         (1, 'float16'), (1, 'float32')))
def test_grad_route_declines_other_policies_and_dtypes(policy, dtype):
    jt, route = _route_runtime()
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0), _reduction_policy(jt, policy):
        args = _route_tensors(jt, _route_values(), (True, True, True), dtype)
        assert not route._supports_full_reduction_bf16_backward(*args)
        assert route.lt_linear_cuda(*args) is None
    assert jt.core.backend_fallback_count() == initial


@pytest.mark.parametrize('boundary', ('strided', 'cpu', 'amp', 'below_threshold'))
def test_grad_route_respects_real_layout_device_amp_and_size(boundary):
    jt, route = _route_runtime()
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0), _reduction_policy(jt, 1):
        x, weight, bias = _route_tensors(jt, _route_values(), (True, True, True))
        if boundary == 'strided':
            x = jt.array(np.zeros((1, 64, 128), dtype=np.float32)).bfloat16().to_device(0)[:, ::2, :]
            x.start_grad()
            assert list(x.shape) == [1, 32, 128] and not x._storage_is_contiguous()
        elif boundary == 'cpu':
            token = jt.core._set_construction_placement(0, 0)
            try:
                x, weight, bias = (jt.array(value).bfloat16().start_grad()
                                   for value in _route_values())
            finally:
                jt.core._restore_construction_placement(token)
            for value in (x, weight, bias):
                value.sync()
                assert value.location() == 'cpu' and value.placement_backend == 0
        elif boundary == 'below_threshold':
            x = x[:, :1, :].contiguous().start_grad()
            assert int(np.prod(x.shape[:-1])) * 128 * 128 < (1 << 18)
        with jt.flag_scope(amp_reg=jt.amp_flags.prefer16 if boundary == 'amp' else 0):
            assert not route._supports_full_reduction_bf16_backward(x, weight, bias)
            assert route.lt_linear_cuda(x, weight, bias) is None
    assert jt.core.backend_fallback_count() == initial


@pytest.mark.parametrize("autocast", [False, True])
def test_default_bf16_frozen_projection_replay(autocast):
    jt, route = _route_runtime()
    initial = jt.core.backend_fallback_count()
    values = _route_values(dyadic=True)
    with jt.flag_scope(use_cuda=1, amp_reg=0), _reduction_policy(jt, 0):
        args = _route_tensors(jt, values, (True, False, False))
        with jt.flag_scope(amp_reg=int(jt.amp_flags.prefer_bfloat16) if autocast else 0):
            with jt.no_grad():
                frozen = route.lt_linear_cuda(*args)
            replay = route.lt_linear_cuda(*args)
        assert frozen is not None and replay is not None
        np.testing.assert_array_equal(_route_host(replay), _route_host(frozen))
        dx = jt.grad(replay.float32().sum(), args[0])
        expected = _bf16(values[1].astype(np.float64).sum(axis=0))
        np.testing.assert_array_equal(_route_host(dx), np.broadcast_to(expected, values[0].shape))
        for mask in ((True, True, False), (True, False, True)):
            assert route.lt_linear_cuda(*_route_tensors(jt, values, mask)) is None
    assert jt.core.backend_fallback_count() == initial
