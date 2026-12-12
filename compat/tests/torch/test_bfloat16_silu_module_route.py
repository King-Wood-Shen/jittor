"""CUDA BF16 SiLU module calls retain canonical opmath on cold/hot paths."""
from contextlib import nullcontext

import numpy as np
import pytest
import jittor as jt
import torch
from _helpers import capability

pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def _cuda_frontend():
    if not capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime required')
    assert hasattr(torch, '_torch_compat_install_context')
    fallback = jt.core.backend_fallback_count()
    yield
    assert jt.core.backend_fallback_count() == fallback


def _values():
    # Dense BF16 sigmoid rounding boundaries, including both signs and zero.
    return np.linspace(-9, 9, 2049, dtype=np.float32).reshape(3, 683)


def _host(value):
    assert str(value.device) == 'cuda:0'
    value.sync()
    assert value.location() == 'device'
    return value.detach().float().cpu().numpy().copy()


def _empty_hook(module, args, result):
    return None


@pytest.mark.parametrize('requires_grad', (False, True))
@pytest.mark.parametrize('autocast', (False, True))
def test_bf16_silu_first_and_hot_module_match_function_and_empty_hook(requires_grad, autocast):
    module = torch.nn.SiLU().cuda()
    hooked = torch.nn.SiLU().cuda()
    handle = hooked.register_forward_hook(_empty_hook)
    x = torch.tensor(_values(), dtype=torch.bfloat16, device='cuda:0', requires_grad=requires_grad)
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16) if autocast else nullcontext():
            with nullcontext() if requires_grad else torch.no_grad():
                expected = torch.nn.functional.silu(x)
                assert expected.dtype == torch.bfloat16
                reference = _host(expected)
                for _ in range(3):
                    actual = module(x)
                    observed = hooked(x)
                    assert actual.dtype == observed.dtype == torch.bfloat16
                    assert actual.requires_grad == observed.requires_grad == expected.requires_grad
                    np.testing.assert_array_equal(_host(actual), reference)
                    np.testing.assert_array_equal(_host(observed), reference)
        assert len(getattr(module, '_forward_hooks', {})) == 0
    finally:
        handle.remove()


@pytest.mark.parametrize('autocast', (False, True))
def test_bf16_silu_module_first_gradient_and_nonlinear_hvp_match_canonical(autocast):
    module = torch.nn.SiLU().cuda()
    # Warm the precise module instance before constructing the AD graph.
    with torch.no_grad():
        _host(module(torch.tensor(_values(), dtype=torch.bfloat16, device='cuda:0')))
    records = []
    for call in (module, torch.nn.functional.silu):
        x = torch.tensor(_values(), dtype=torch.bfloat16, device='cuda:0', requires_grad=True)
        with torch.autocast('cuda', dtype=torch.bfloat16) if autocast else nullcontext():
            y = call(x)
            loss = y.float().square().sum()
        # Compare native differentiated graphs with identical rounded forward
        # values, rather than substituting a continuous FP64 second derivative.
        first, = torch.autograd.grad(loss, x, create_graph=True)
        direction = torch.tensor(np.full(x.shape, .125, dtype=np.float32), device='cuda:0')
        second, = torch.autograd.grad((first.float() * direction).sum(), x)
        assert y.dtype == first.dtype == second.dtype == torch.bfloat16
        records.append(tuple(_host(value) for value in (y, first, second)))
    for actual, expected in zip(records[0], records[1]):
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual, expected)
    assert np.count_nonzero(records[0][1]) and np.count_nonzero(records[0][2])


def test_float32_silu_module_hot_path_retains_existing_arithmetic():
    module = torch.nn.SiLU().cuda()
    x = torch.tensor(_values(), dtype=torch.float32, device='cuda:0')
    with torch.no_grad():
        expected = _host(x * x.sigmoid())
        for _ in range(3):
            actual = module(x)
            assert actual.dtype == torch.float32
            np.testing.assert_array_equal(_host(actual), expected)
