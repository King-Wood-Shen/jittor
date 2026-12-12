"""Rounding-sensitive public autograd contracts; no framework-derived oracle.

The fixtures deliberately cross a BF16 rounding midpoint.  Each intermediate
addition, rather than an FP32 sum rounded once, is part of the contract.
"""
import numpy as np
import pytest
import torch
import jittor as jt
from _helpers import capability
from _helpers.precision_reference import round_bfloat16
from jittor._runtime.fallback import forbid_backend_fallbacks

pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def _cuda_contract():
    if not capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('real CUDA runtime required')
    assert hasattr(torch, '_torch_compat_install_context')
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        yield
        jt.sync_all(True)
    assert jt.core.backend_fallback_count() == before


def _host(value):
    return value.detach().float().cpu().numpy().copy()


def _exact(value, expected):
    np.testing.assert_array_equal(_host(value), np.asarray(expected, dtype=np.float32))


def _fold(values, dtype='bf16'):
    """Independent host IEEE round-to-nearest-even after EVERY addition."""
    def rounded(value):
        array = np.asarray([value], dtype=np.float32)
        if dtype == 'bf16':
            return float(round_bfloat16(array)[0])
        return float(array.astype(np.float16 if dtype == 'f16' else np.float32)[0])
    result = rounded(values[0])
    for value in values[1:]:
        result = rounded(result + rounded(value))
    return result


def _leaf(dtype=torch.bfloat16, device='cuda'):
    return torch.tensor([1.], dtype=dtype, device=device, requires_grad=True)


def _branches(value, coefficients, events=None):
    class Scale(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, coefficient, label):
            ctx.coefficient, ctx.label = coefficient, label
            return x * coefficient

        @staticmethod
        def backward(ctx, gradient):
            if events is not None:
                events.append(ctx.label)
            return gradient * ctx.coefficient, None, None
    pieces = [Scale.apply(value, coefficient, index)
              for index, coefficient in enumerate(coefficients)]
    loss = pieces[0]
    for piece in pieces[1:]:
        loss = loss + piece
    return loss.sum()


def _legacy(loss, target, retain_graph=False):
    # The default native entry MUST remain independent of the Torch policy.
    return jt.core.grad_optional(loss, [target], retain_graph)[0]


@pytest.mark.parametrize('coefficients', [(256., 1., -256.),
                                          (256., 1., -256., 1.)])
@pytest.mark.parametrize('reverse_creation', [False, True])
def test_nonleaf_creation_order_midpoints(coefficients, reverse_creation):
    coefficients = coefficients[::-1] if reverse_creation else coefficients
    expected = _fold(coefficients[::-1])
    legacy_expected = _fold(coefficients)
    assert expected != legacy_expected, 'fixture must distinguish the two orders'
    x = _leaf()
    middle = x.square()
    loss = _branches(middle, coefficients)
    result, = torch.autograd.grad(loss, (middle,), retain_graph=True)
    assert result.dtype == torch.bfloat16 and result.device.type == 'cuda'
    _exact(result, [expected])
    _exact(_legacy(loss, middle), [legacy_expected])
    assert x.grad is None


@pytest.mark.parametrize('entry', ['grad', 'public', 'tensor'])
def test_callback_execution_order_is_not_changed(entry):
    def run(legacy):
        events = []
        x = _leaf()
        middle = x.square()
        loss = _branches(middle, (256., 1., -256.), events)
        if legacy:
            result = _legacy(loss, x)
        elif entry == 'grad':
            result, = torch.autograd.grad(loss, (x,))
        elif entry == 'public':
            torch.autograd.backward(loss)
            result = x.grad
        else:
            loss.backward()
            result = x.grad
        return events, _host(result)
    old_events, old_result = run(True)
    new_events, new_result = run(False)
    assert sorted(old_events) == [0, 1, 2]
    assert new_events == old_events
    np.testing.assert_array_equal(old_result, [0.])
    np.testing.assert_array_equal(new_result, [2.])


def test_different_depth_uses_ready_order_not_terminal_creation_order():
    class Pass(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.clone()
        @staticmethod
        def backward(ctx, gradient):
            return gradient
    x = _leaf()
    middle = x.square()
    a, b, c = [Pass.apply(middle) for _ in range(3)]
    # Finish in C/B/A order, while the forks nearest middle were made A/B/C.
    c = c * -256.
    b = Pass.apply(b) * 1.
    a = Pass.apply(Pass.apply(Pass.apply(a))) * 256.
    loss = (a + b + c).sum()
    actual, = torch.autograd.grad(loss, (middle,))
    _exact(actual, [_fold((-256., 1., 256.))])


@pytest.mark.parametrize('multioutput', [False, True])
def test_grouped_repeated_input_slots_are_not_reversed(multioutput):
    eps = 2. ** -8
    class Pair(torch.autograd.Function):
        @staticmethod
        def forward(ctx, left, right):
            if multioutput:
                return left * eps, -right
            return left * eps - right
        @staticmethod
        def backward(ctx, *gradients):
            if multioutput:
                return gradients[0] * eps, -gradients[1]
            return gradients[0] * eps, -gradients[0]
    x = _leaf()
    middle = x.square()
    pair = Pair.apply(middle, middle)
    standalone = middle * torch.ones_like(middle)
    if multioutput:
        loss = (pair[0] + pair[1] + standalone).sum()
    else:
        loss = (pair + standalone).sum()
    result, = torch.autograd.grad(loss, (middle,))
    # Standalone is ready first, then the grouped callback's ORIGINAL slots.
    _exact(result, [_fold((1., eps, -1.))])
    assert _fold((1., -1., eps)) != _fold((1., eps, -1.))


def test_repeated_edge_and_nonzero_mixed_hvp():
    x = _leaf()
    middle = x.square()
    first, = torch.autograd.grad((middle * middle).sum(), (x,), create_graph=True)
    second, = torch.autograd.grad(first.sum(), (x,))
    _exact(first, [4.])
    _exact(second, [12.])
    x = torch.tensor([1., 2.], device='cuda', dtype=torch.bfloat16, requires_grad=True)
    w = torch.tensor([2., 1.], device='cuda', dtype=torch.bfloat16, requires_grad=True)
    h = x * w
    loss = (h.square() + h * x + h * w).sum()
    gx, gw = torch.autograd.grad(loss, (x, w), create_graph=True)
    _exact(gx, [16., 9.])
    _exact(gw, [9., 16.])
    vx = torch.tensor([1., 2.], device='cuda', dtype=torch.bfloat16)
    vw = torch.tensor([-1., 1.], device='cuda', dtype=torch.bfloat16)
    hx, hw = torch.autograd.grad((gx * vx).sum() + (gw * vw).sum(), (x, w))
    _exact(hx, [-2., 22.])
    _exact(hw, [10., 40.])


@pytest.mark.parametrize('device,dtype,coefficients,host_dtype', [
    ('cpu', torch.bfloat16, (256., 1., -256.), 'bf16'),
    ('cuda', torch.float32, (1., 2. ** -24, -1.), 'f32'),
    ('cuda', torch.float16, (1., 2. ** -11, -1.), 'f16'),
])
def test_noneligible_dtype_or_device_keeps_legacy(device, dtype, coefficients, host_dtype):
    assert _fold(coefficients, host_dtype) != _fold(coefficients[::-1], host_dtype)
    with jt.flag_scope(use_cuda=int(device == 'cuda')):
        x = _leaf(dtype, device)
        middle = x.square()
        loss = _branches(middle, coefficients)
        value, = torch.autograd.grad(loss, (middle,), retain_graph=True)
        _exact(value, [_fold(coefficients, host_dtype)])
        _exact(value, _host(_legacy(loss, middle)))
        assert value.dtype == dtype and value.device.type == device


@pytest.mark.parametrize('reverse_creation', [False, True])
def test_leaf_and_independent_parameter_aliases_keep_legacy(reverse_creation):
    coefficients = (256., 1., -256.)
    if reverse_creation:
        coefficients = coefficients[::-1]
    for aliases in (False, True):
        parameter = torch.nn.Parameter(_leaf().detach())
        if aliases:
            # Independent consumer views must converge at the original leaf;
            # the same parameter's leaf accumulation must not be reordered.
            pieces = [parameter.view(1) * coefficient for coefficient in coefficients]
            loss = (pieces[0] + pieces[1] + pieces[2]).sum()
        else:
            loss = _branches(parameter, coefficients)
        actual, = torch.autograd.grad(loss, (parameter,), retain_graph=True)
        _exact(actual, [_fold(coefficients)])
        _exact(actual, _host(_legacy(loss, parameter)))
        assert parameter.grad is None



@pytest.mark.parametrize('reverse_creation', [False, True])
@pytest.mark.parametrize('alias_kind', ['view', 'transpose', 'cast_view'])
def test_shared_parameter_view_or_cast_chain_keeps_leaf_accumulation(alias_kind, reverse_creation):
    coefficients = (256., 1., -256.)
    if reverse_creation:
        coefficients = coefficients[::-1]
    dtype = torch.float32 if alias_kind == 'cast_view' else torch.bfloat16
    parameter = torch.nn.Parameter(torch.ones((1, 1), dtype=dtype, device='cuda'))
    if alias_kind == 'cast_view':
        shared = parameter.to(dtype=torch.bfloat16).reshape(1)
    elif alias_kind == 'transpose':
        shared = parameter.transpose(0, 1)
    else:
        shared = parameter.view(1)
    loss = _branches(shared, coefficients)
    gradient, = torch.autograd.grad(loss, (parameter,), retain_graph=True)
    _exact(gradient, np.full((1, 1), _fold(coefficients), dtype=np.float32))
    _exact(gradient, _host(_legacy(loss, parameter)))
    assert gradient.dtype == dtype and parameter.grad is None


def test_retained_graph_repeated_backward_unused_and_policy_is_per_call():
    x, unused = _leaf(), _leaf()
    middle = x.square()
    loss = _branches(middle, (256., 1., -256.))
    first, missing = torch.autograd.grad(loss, (middle, unused),
                                         retain_graph=True, allow_unused=True)
    second, = torch.autograd.grad(loss, (middle,), retain_graph=True)
    assert missing is None and unused.grad is None
    _exact(first, [1.])
    _exact(second, [1.])
    _exact(_legacy(loss, middle, True), [0.])
    loss.backward(retain_graph=True)
    _exact(x.grad, [2.])
    loss.backward()
    _exact(x.grad, [4.])
    assert unused.grad is None
    # A subsequent independent native call cannot inherit the Torch choice.
    other = _leaf()
    nonleaf = other.square()
    _exact(_legacy(_branches(nonleaf, (256., 1., -256.)), nonleaf), [0.])


@pytest.mark.parametrize('entry', ['grad', 'public', 'tensor'])
def test_reentrant_checkpoint_selects_policy_for_each_backward_entry(entry):
    calls = []
    def body(value):
        calls.append(torch.is_grad_enabled())
        return _branches(value.square(), (256., 1., -256.))
    x = _leaf()
    loss = torch.utils.checkpoint.checkpoint(body, x, use_reentrant=True)
    if entry == 'grad':
        gradient, = torch.autograd.grad(loss, (x,))
        assert x.grad is None
    elif entry == 'public':
        torch.autograd.backward(loss)
        gradient = x.grad
    else:
        loss.backward()
        gradient = x.grad
    _exact(gradient, [2.])
    assert len(calls) == 2, 'one original forward and one recomputation required'
