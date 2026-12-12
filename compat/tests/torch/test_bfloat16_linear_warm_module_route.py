"""Warm nested Linear uses the requested strict BF16 input adjoints."""
from contextlib import nullcontext
import itertools
import sys
import numpy as np
import pytest
import torch
import jittor as jt
from _helpers import capability
from _helpers.bf16_linear_reference import _explicit_bf16_hvp
from _helpers.cuda_tensor_values import torch_bfloat16_cuda_values as _cuda_values
from jittor.compat.torch.frontend import tensor_frontend

pytestmark = pytest.mark.cuda


def _capture_frontend_state():
    precision = tuple(jt.core._get_float32_precision())
    try:
        factory_type = type(jt.core.meta_empty((1,), 'float32'))
    finally:
        jt.core._reset_float32_precision(precision)
    return (precision, factory_type, int(jt.flags.amp_reg), bool(torch.is_grad_enabled()),
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k,
            str(torch.get_default_device()), str(torch.get_default_dtype()))



def _canonical_lt_module():
    public = torch.nn.functional.linear
    owner = sys.modules[public.__module__]
    context = owner.get_install_context(owner.jt)
    delegate = context.state['nn_functional_native']['_jt_linear']
    entry = delegate.__globals__['_lt_linear_cuda']
    module = sys.modules[entry.__module__]
    assert module.lt_linear_cuda is entry
    return module


class _NestedLinear(torch.nn.Module):
    def __init__(self, values, mask):
        super().__init__()
        self.projection = torch.nn.Linear(512, 128, bias=False, device='cuda:0', dtype=torch.bfloat16)
        with torch.no_grad():
            self.projection.weight.copy_(torch.tensor(values[1], device='cuda:0', dtype=torch.bfloat16))
        self.projection.weight.requires_grad_(True)
        self.projection.weight.requires_grad_(mask[1])
        self.entries = []

    def forward(self, x):
        leaf = self.projection
        owner = type(leaf)._nn_frontend_owner
        dispatch = getattr(type(leaf), '_dispatch_call')
        scope = dispatch.__globals__
        self.entries.append((int(owner.native_module._call_depth), id(leaf) in scope['_published_ids'],
                             scope['_pipeline_state']['threshold'],
                             {name: len(vars(leaf).get(name, {})) for name in
                              ('_forward_hooks', '_forward_pre_hooks', '_input_backward_hooks', '_output_backward_hooks')}))
        return leaf(x)


def _exercise_warm_module(mask, autocast, hvp, monkeypatch):
    if not capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime required')
    assert hasattr(torch, '_torch_compat_install_context')
    policy = torch.backends.cuda.matmul
    saved = (policy.allow_bf16_reduced_precision_reduction, policy.allow_bf16_reduced_precision_reduction_split_k)
    precision = torch.get_float32_matmul_precision()
    initial_fallback = jt.core.backend_fallback_count()
    try:
        torch.set_float32_matmul_precision('highest')
        policy.allow_bf16_reduced_precision_reduction = False
        rng = np.random.RandomState(255649)
        values = (rng.randint(-2, 3, (2, 3, 512)).astype(np.float32) / 32,
                  rng.randint(-2, 3, (128, 512)).astype(np.float32) / 32)
        directions = tuple(rng.randint(-2, 3, v.shape).astype(np.float32) / 32 for v in values)
        expected = _explicit_bf16_hvp(values, directions, mask)
        module = _NestedLinear(values, mask)
        x = torch.tensor(values[0], dtype=torch.bfloat16, device='cuda:0', requires_grad=True)
        x.requires_grad_(mask[0])
        with torch.no_grad():
            with torch.autocast('cuda', dtype=torch.bfloat16) if autocast else nullcontext():
                warmed = module(x)
        warmed.sync()
        del warmed
        route = _canonical_lt_module()
        calls = []
        original = route._lt_linear_biasless_forward
        original_dw = route._lt_bf16_weight_adjoint_forward
        phase = 'forward'
        def observed(a, weight):
            calls.append((phase, tuple(a.shape), tuple(weight.shape), int(jt.flags.amp_reg),
                          int(jt.core.bf16_reduction_state()), 'linear'))
            return original(a, weight)
        def observed_dw(g, x):
            calls.append((phase, tuple(g.shape), tuple(x.shape), int(jt.flags.amp_reg),
                          int(jt.core.bf16_reduction_state()), 'weight'))
            return original_dw(g, x)
        with monkeypatch.context() as patch:
            patch.setattr(route, '_lt_linear_biasless_forward', observed)
            patch.setattr(route, '_lt_bf16_weight_adjoint_forward', observed_dw)
            with torch.autocast('cuda', dtype=torch.bfloat16) if autocast else nullcontext():
                y = module(x)
                loss = y.float().square().sum()
            depth, published, threshold, hooks = module.entries[-1]
            assert depth > 0 and published and threshold == 0, 'Warm native shortcut conditions not established'
            assert all(count == 0 for count in hooks.values()), 'Regression must run without hooks'
            assert y.dtype == torch.bfloat16 and y.requires_grad is any(mask)
            forward_calls = [call for call in calls if call[0] == 'forward']
            assert len(forward_calls) == int(autocast or any(mask)), 'AMP64 forward or requested dX/dW must decline to canonical Lt'
            assert all(call[1:3] == ((2, 3, 512), (128, 512)) and call[4] == 1 for call in forward_calls)
            inputs = tuple(value for value, needed in zip((x, module.projection.weight), mask) if needed)
            vectors = tuple(torch.tensor(v, dtype=torch.bfloat16, device='cuda:0')
                            for v, needed in zip(directions, mask) if needed)
            policy.allow_bf16_reduced_precision_reduction = True
            first = second = ()
            with tensor_frontend(type(x), like=x, default_placement=False):
                before = _capture_frontend_state()
                assert before[1] is type(x)
                if inputs:
                    phase = 'first_backward'
                    first = torch.autograd.grad(loss, inputs, create_graph=hvp)
                    assert _capture_frontend_state() == before
                    backward_calls = [call for call in calls if call[0] == 'first_backward']
                    dx_calls = [call for call in backward_calls
                                if call[5] == 'linear']
                    dw_calls = [call for call in backward_calls
                                if call[5] == 'weight']
                    assert len(dx_calls) == int(mask[0]), 'Missing or unrequested strict Lt input adjoint'
                    assert len(dw_calls) == int(mask[1]), 'Missing or unrequested natural-layout strict Lt weight adjoint'
                    assert len(backward_calls) == len(dx_calls) + len(dw_calls), 'Unexpected first-order Lt route'
                    assert all(call[1:3] == ((2, 3, 128), (512, 128)) for call in dx_calls)
                    assert all(call[1:3] == ((6, 128), (6, 512)) for call in dw_calls)
                    assert all(call[3:5] == (0, 1) for call in backward_calls)
                if hvp:
                    phase = 'second_backward'
                    second = torch.autograd.grad(sum((g * v).sum() for g, v in zip(first, vectors)), inputs)
                    assert _capture_frontend_state() == before
            np.testing.assert_array_equal(_cuda_values(y), expected['y'])
            labels = tuple(name for name, needed in zip(('x', 'w'), mask) if needed)
            for prefix, gradients in (('g', first), ('h', second)):
                for name, gradient in zip(labels, gradients):
                    actual = _cuda_values(gradient)
                    reference = expected[prefix + name]
                    assert np.isfinite(actual).all() and np.count_nonzero(actual), prefix + name
                    assert np.isfinite(reference).all() and np.count_nonzero(reference), prefix + name
                    np.testing.assert_allclose(actual, reference, rtol=.016, atol=1e-5,
                                               err_msg='warm module ' + prefix + name)
        assert int(jt.flags.amp_reg) == 0 and policy.allow_bf16_reduced_precision_reduction is True
        assert jt.core.backend_fallback_count() == initial_fallback
    finally:
        policy.allow_bf16_reduced_precision_reduction = saved
        torch.set_float32_matmul_precision(precision)


@pytest.mark.parametrize('mask', tuple(itertools.product((False, True), repeat=2)))
@pytest.mark.parametrize('autocast', (False, True))
def test_warm_nested_linear_forward_and_requested_first_adjoints(mask, autocast, monkeypatch):
    _exercise_warm_module(mask, autocast, False, monkeypatch)


@pytest.mark.parametrize('mask', ((True, False), (False, True), (True, True)))
@pytest.mark.parametrize('autocast', (False, True))
def test_warm_nested_linear_mixed_hvp_against_explicit_bf16_reference(mask, autocast, monkeypatch):
    _exercise_warm_module(mask, autocast, True, monkeypatch)
