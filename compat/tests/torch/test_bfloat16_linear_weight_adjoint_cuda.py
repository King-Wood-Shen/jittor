"""Explicit BF16 Linear weight adjoints: small classic forward and strict Lt dW."""
from contextlib import nullcontext
import itertools
import sys
import numpy as np
import pytest
import torch
import jittor as jt
from _helpers import capability
from _helpers.bf16_linear_reference import _bf16_dot
from _helpers.precision_reference import round_bfloat16 as _bf16
from jittor.compat.torch.frontend import tensor_frontend

pytestmark = pytest.mark.cuda
_SHAPES = ((1, 140, 8), (2, 3, 512))


def _backend():
    public = torch.nn.functional.linear
    owner = sys.modules[public.__module__]
    context = owner.get_install_context(owner.jt)
    native = context.state['nn_functional_native']['_jt_linear']
    entry = native.__globals__['_lt_linear_cuda']
    backend = sys.modules[entry.__module__]
    assert backend.lt_linear_cuda is entry
    return backend


def _state():
    raw = tuple(jt.core._get_float32_precision())
    try:
        factory = type(jt.core.meta_empty((1,), 'float32'))
    finally:
        jt.core._reset_float32_precision(raw)
    return (raw, factory, int(jt.flags.amp_reg), bool(torch.is_grad_enabled()),
            str(torch.get_default_device()), str(torch.get_default_dtype()),
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)


@pytest.fixture(autouse=True)
def _runtime_policy():
    if not capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA required; a skip is not acceptance')
    assert hasattr(torch, '_torch_compat_install_context')
    policy = torch.backends.cuda.matmul
    saved = (policy.allow_bf16_reduced_precision_reduction,
             policy.allow_bf16_reduced_precision_reduction_split_k)
    precision = torch.get_float32_matmul_precision()
    fallback = jt.core.backend_fallback_count()
    try:
        torch.set_float32_matmul_precision('highest')
        policy.allow_bf16_reduced_precision_reduction = False
        yield
    finally:
        policy.allow_bf16_reduced_precision_reduction = saved
        torch.set_float32_matmul_precision(precision)
    assert jt.core.backend_fallback_count() == fallback


def _values(shape):
    rng = np.random.RandomState(257534 + shape[-1])
    return tuple(rng.randint(-2, 3, s).astype(np.float32) / 32 for s in
                 (shape, (128, shape[-1]), shape[:-1] + (128,)))


def _tensor(a, requested=False):
    value = torch.tensor(a, dtype=torch.bfloat16, device='cuda:0')
    value.requires_grad_(True)
    value.requires_grad_(requested)
    assert bool(value.requires_grad) == requested
    return value


def _host(value):
    assert value.dtype == torch.bfloat16 and str(value.device) == 'cuda:0'
    value.sync()
    assert value.location() == 'device'
    result = value.detach().float().cpu().contiguous().numpy().copy()
    assert np.isfinite(result).all()
    return result


def _check(value, expected):
    actual = _host(value)
    assert np.isfinite(expected).all() and np.count_nonzero(expected)
    assert np.count_nonzero(actual)
    np.testing.assert_allclose(actual, expected, rtol=.016, atol=1e-5)


class _NestedLinear(torch.nn.Module):
    def __init__(self, weight, requested):
        super().__init__()
        self.projection = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False,
                                          device='cuda:0', dtype=torch.bfloat16)
        with torch.no_grad():
            self.projection.weight.copy_(_tensor(weight))
        self.projection.weight.requires_grad_(True)
        self.projection.weight.requires_grad_(requested)

    def forward(self, x):
        return self.projection(x)


@pytest.mark.parametrize('shape', _SHAPES)
@pytest.mark.parametrize('amp', (False, True))
@pytest.mark.parametrize('mask', tuple(itertools.product((False, True), repeat=2)))
@pytest.mark.parametrize('route', ('functional', 'module'))
def test_weight_adjoint_masks_cold_and_warm(shape, amp, mask, route, monkeypatch):
    backend = _backend()
    small_calls, dw_calls = [], []
    execute = backend._FullReductionBf16ClassicLinear.execute
    helper = backend._full_reduction_bf16_weight_adjoint

    def observed_execute(context, *args):
        small_calls.append(tuple(args[0].shape))
        return execute(context, *args)

    def observed_dw(g, x):
        dw_calls.append((tuple(g.shape), tuple(x.shape), int(jt.flags.amp_reg),
                         int(jt.core.bf16_reduction_state())))
        return helper(g, x)

    monkeypatch.setattr(backend._FullReductionBf16ClassicLinear, 'execute', observed_execute)
    monkeypatch.setattr(backend, '_full_reduction_bf16_weight_adjoint', observed_dw)
    a, weight, dy = _values(shape)
    module = _NestedLinear(weight, mask[1])
    w = module.projection.weight if route == 'module' else _tensor(weight, mask[1])
    call = module if route == 'module' else lambda x: torch.nn.functional.linear(x, w)
    small = int(np.prod(shape)) * 128 < 1 << 18
    reference_y = _bf16_dot(a.reshape(-1, shape[-1]), weight.T, 32, 32).reshape(shape[:-1] + (128,))
    reference_dx = _bf16_dot(dy, weight, 32, 32)
    reference_dw = _bf16_dot(dy.reshape(-1, 128).T, a.reshape(-1, shape[-1]), 32, 32)
    for iteration in range(2):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        # Cold first; explicit no-grad warmup before the second call.
        if iteration:
            before = len(small_calls)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16) if amp else torch.no_grad():
                warm = call(_tensor(a, mask[0]))
            warm.sync()
            assert len(small_calls) == before, 'No-grad must not build the small training wrapper'
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        x = _tensor(a, mask[0])
        before = len(small_calls)
        with torch.autocast('cuda', dtype=torch.bfloat16) if amp else nullcontext():
            y = call(x)
            loss = (y.float() * _tensor(dy).float()).sum()
        assert bool(y.requires_grad) == any(mask)
        assert len(small_calls) - before == int(small and mask[1])
        np.testing.assert_array_equal(_host(y), reference_y)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        before = len(dw_calls)
        inputs = tuple(v for v, needed in zip((x, w), mask) if needed)
        with tensor_frontend(type(x), like=x, default_placement=False):
            state = _state()
            grads = torch.autograd.grad(loss, inputs) if inputs else ()
            assert _state() == state
        assert len(dw_calls) - before == int(mask[1])
        assert all(item[2:] == (0, 1) for item in dw_calls[before:])
        for gradient, expected in zip(grads, (r for r, needed in zip((reference_dx, reference_dw), mask) if needed)):
            _check(gradient, expected)
        assert x.grad is None and w.grad is None  # autograd.grad does not accumulate leaves


@pytest.mark.parametrize('shape', _SHAPES)
@pytest.mark.parametrize('amp', (False, True))
@pytest.mark.parametrize('pair', ((0, 1), (1, 0), (1, 2), (2, 1)))
def test_weight_adjoint_mixed_hvp_including_external_dy(shape, amp, pair, monkeypatch):
    backend = _backend()
    calls = []
    helper = backend._full_reduction_bf16_weight_adjoint

    def observed(g, x):
        calls.append((tuple(g.shape), tuple(x.shape)))
        return helper(g, x)

    monkeypatch.setattr(backend, '_full_reduction_bf16_weight_adjoint', observed)
    arrays = _values(shape)
    tensors = tuple(_tensor(a, True) for a in arrays)
    x, w, dy = tensors
    rng = np.random.RandomState(257535)
    first_index, second_index = pair
    direction = rng.randint(-2, 3, arrays[first_index].shape).astype(np.float32) / 32
    a, weight, cot = arrays
    flat = a.reshape(-1, shape[-1])
    gf = cot.reshape(-1, 128)
    if pair == (0, 1):
        expected = _bf16_dot(gf.T, direction.reshape(flat.shape), 32, 32)
    elif pair == (1, 0):
        expected = _bf16_dot(cot, direction, 32, 32)
    elif pair == (1, 2):
        expected = _bf16_dot(flat, direction.T, 32, 32).reshape(cot.shape)
    else:
        expected = _bf16_dot(direction.reshape(-1, 128).T, flat, 32, 32)
    first_expected = (_bf16_dot(cot, weight, 32, 32) if first_index == 0 else
                      _bf16_dot(gf.T, flat, 32, 32) if first_index == 1 else
                      _bf16_dot(flat, weight.T, 32, 32).reshape(cot.shape))
    with torch.autocast('cuda', dtype=torch.bfloat16) if amp else nullcontext():
        y = torch.nn.functional.linear(x, w)
        loss = (y.float() * dy.float()).sum()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    with tensor_frontend(type(x), like=x, default_placement=False):
        state = _state()
        first = torch.autograd.grad(loss, tensors[first_index], create_graph=True)[0]
        assert _state() == state
        second = torch.autograd.grad((first * _tensor(direction)).sum(), tensors[second_index])[0]
        assert _state() == state
    assert calls, 'Mixed derivative must exercise the actual strict weight-adjoint helper'
    _check(first, first_expected)
    _check(second, expected)
