"""Strict BF16 bias Linear gradients and HVP against independent references.
30 CUDA cases: 16 masks/AMP, 6 frozen-zero-bias HVP, 8 bias cross HVP.
No old candidate graph is used as numerical oracle. Run in Torch frontend mode.
"""
from contextlib import nullcontext
import itertools
import sys
import numpy as np
import pytest
import torch
import jittor as jt
from _helpers import capability
from _helpers.precision_reference import round_bfloat16 as R
from _helpers.bf16_linear_reference import _explicit_bf16_hvp, _bf16_dot
from jittor.compat.torch.frontend import tensor_frontend

pytestmark = pytest.mark.cuda


def _route():
    public = torch.nn.functional.linear
    owner = sys.modules[public.__module__]
    ctx = owner.get_install_context(owner.jt)
    native = ctx.state['nn_functional_native']['_jt_linear']
    entry = native.__globals__['_lt_linear_cuda']
    route = sys.modules[entry.__module__]
    assert route.lt_linear_cuda is entry
    return route


def _state():
    raw = tuple(jt.core._get_float32_precision())
    try:
        factory = type(jt.core.meta_empty((1,), 'float32'))
    finally:
        jt.core._reset_float32_precision(raw)
    return (raw, factory, int(jt.flags.amp_reg),
            str(torch.get_default_dtype()), str(torch.get_default_device()),
            torch.is_grad_enabled(),
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)


@pytest.fixture(autouse=True)
def _policy():
    if not capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime required; skip is not acceptance')
    assert hasattr(torch, '_torch_compat_install_context')
    policy = torch.backends.cuda.matmul
    previous = (policy.allow_bf16_reduced_precision_reduction,
                policy.allow_bf16_reduced_precision_reduction_split_k)
    precision = torch.get_float32_matmul_precision()
    fallback = jt.core.backend_fallback_count()
    try:
        torch.set_float32_matmul_precision('highest')
        policy.allow_bf16_reduced_precision_reduction = False
        yield
    finally:
        policy.allow_bf16_reduced_precision_reduction = previous
        torch.set_float32_matmul_precision(precision)
    assert jt.core.backend_fallback_count() == fallback


def _tensor(a, needed=False):
    v = torch.tensor(a, dtype=torch.bfloat16, device='cuda:0')
    # Test reversible freeze, not merely construction-time stop-grad.
    v.requires_grad_(True)
    v.requires_grad_(needed)
    assert bool(v.requires_grad) == needed
    return v


def _host(v):
    assert v.dtype == torch.bfloat16 and str(v.device) == 'cuda:0'
    v.sync()
    assert v.location() == 'device'
    a = v.detach().float().cpu().numpy().copy()
    assert np.isfinite(a).all()
    return a


def _check(actual, expected):
    a = _host(actual)
    assert np.isfinite(expected).all() and np.count_nonzero(expected)
    assert np.count_nonzero(a)
    np.testing.assert_allclose(a, expected, rtol=.016, atol=1e-5)


def _sum(a):
    exact = np.asarray(a, np.float64).sum(axis=tuple(range(a.ndim-1)))
    np.testing.assert_array_equal(exact, exact.astype(np.float32).astype(np.float64))
    return R(exact)


@pytest.fixture
def strict_spy(monkeypatch):
    route = _route()
    original = route._lt_linear_biasless_forward
    original_dw = route._lt_bf16_weight_adjoint_forward
    calls = []
    def wrapped(x, w):
        calls.append((tuple(x.shape), tuple(w.shape), int(jt.flags.amp_reg),
                      int(jt.core.bf16_reduction_state()), 'linear'))
        assert str(x.dtype).replace('torch.', '') == 'bfloat16'
        assert str(w.dtype).replace('torch.', '') == 'bfloat16'
        assert calls[-1][3] == 1
        return original(x, w)
    def wrapped_dw(g, x):
        calls.append((tuple(g.shape), tuple(x.shape), int(jt.flags.amp_reg),
                      int(jt.core.bf16_reduction_state()), 'weight'))
        assert str(g.dtype).replace('torch.', '') == 'bfloat16'
        assert str(x.dtype).replace('torch.', '') == 'bfloat16'
        assert calls[-1][3] == 1
        return original_dw(g, x)
    monkeypatch.setattr(route, '_lt_linear_biasless_forward', wrapped)
    monkeypatch.setattr(route, '_lt_bf16_weight_adjoint_forward', wrapped_dw)
    return calls


@pytest.mark.parametrize('mask', tuple(itertools.product((False, True), repeat=3)))
@pytest.mark.parametrize('amp', (False, True))
def test_bias_masks_external_cotangent(mask, amp, strict_spy):
    rng = np.random.RandomState(255649)
    arrays = (rng.randint(-2,3,(2,3,512)).astype(np.float32)/32,
              rng.randint(-2,3,(128,512)).astype(np.float32)/32,
              rng.randint(-2,3,(128,)).astype(np.float32)/32)
    values = tuple(_tensor(a, need) for a,need in zip(arrays,mask))
    dy = rng.randint(-2,3,(2,3,128)).astype(np.float32)/32
    expected = (_bf16_dot(dy, arrays[1],32,32),
                _bf16_dot(dy.reshape(-1,128).T, arrays[0].reshape(-1,512),32,32),
                _sum(dy))
    with torch.autocast('cuda',dtype=torch.bfloat16) if amp else nullcontext():
        y = torch.nn.functional.linear(*values)
        with torch.no_grad():
            frozen = torch.nn.functional.linear(*values)
        np.testing.assert_array_equal(_host(y), _host(frozen))
        loss = (y.float()*torch.tensor(dy,device='cuda:0')).sum()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    before = len(strict_spy)
    with tensor_frontend(type(values[0]),like=values[0],default_placement=False):
        state = _state()
        if any(mask):
            loss.backward()
        assert _state() == state
    backward_calls = strict_spy[before:]
    dx_calls = [c for c in backward_calls if c[4] == 'linear']
    dw_calls = [c for c in backward_calls if c[4] == 'weight']
    assert len(dx_calls) == int(mask[0]), 'Missing or unrequested strict input adjoint'
    assert len(dw_calls) == int(mask[1]), 'Missing or unrequested natural-layout strict weight adjoint'
    assert len(backward_calls) == len(dx_calls) + len(dw_calls), 'Unexpected first-order Lt route'
    assert all(c[:2] == ((2,3,128),(512,128)) for c in dx_calls)
    assert all(c[:2] == ((6,128),(6,512)) for c in dw_calls)
    assert all(c[2:4] == (0,1) for c in backward_calls)
    for value, need, reference in zip(values,mask,expected):
        if need:
            assert value.grad.shape == value.shape
            _check(value.grad,reference)
        else:
            assert value.grad is None


@pytest.mark.parametrize('mask', ((True,False),(False,True),(True,True)))
@pytest.mark.parametrize('amp', (False,True))
def test_frozen_zero_bias_explicit_hvp(mask,amp,strict_spy):
    rng=np.random.RandomState(255649)
    arrays=(rng.randint(-2,3,(2,3,512)).astype(np.float32)/32,
            rng.randint(-2,3,(128,512)).astype(np.float32)/32)
    directions=tuple(rng.randint(-2,3,a.shape).astype(np.float32)/32 for a in arrays)
    expected=_explicit_bf16_hvp(arrays,directions,mask)
    x,w=tuple(_tensor(a,n) for a,n in zip(arrays,mask))
    b=_tensor(np.zeros(128,np.float32))
    inputs=tuple(v for v,n in zip((x,w),mask) if n)
    vectors=tuple(_tensor(v) for v,n in zip(directions,mask) if n)
    with torch.autocast('cuda',dtype=torch.bfloat16) if amp else nullcontext():
        y=torch.nn.functional.linear(x,w,b)
        loss=y.float().square().sum()
    np.testing.assert_array_equal(_host(y),expected['y'])
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=True
    before=len(strict_spy)
    with tensor_frontend(type(x),like=x,default_placement=False):
        state=_state()
        first=torch.autograd.grad(loss,inputs,create_graph=True)
        assert _state()==state
        second=torch.autograd.grad(sum((g*v).sum() for g,v in zip(first,vectors)),inputs)
        assert _state()==state
    # The requested dX must still use Lt; dW is independently verified above.
    if mask[0]:
        assert len(strict_spy)>before
    for prefix,gradients in (('g',first),('h',second)):
        for label,g in zip((n for n,m in zip(('x','w'),mask) if m),gradients):
            _check(g,expected[prefix+label])
    assert b.grad is None


@pytest.mark.parametrize('pair', ((2,0),(0,2),(2,1),(1,2)))
@pytest.mark.parametrize('amp',(False,True))
def test_bias_cross_hvp_explicit_rounding(pair,amp,strict_spy):
    # Exact bounded dyadic FP32 accumulation, with nonzero bias and HVP.
    arrays=(np.full((2,3,512),1/32,np.float32),
            np.full((128,512),1/32,np.float32),np.full(128,1/32,np.float32))
    a,b=pair
    direction=np.full(arrays[a].shape,1/32,np.float32)
    flat=arrays[0].reshape(-1,512); w=arrays[1]
    accumulator=flat.astype(np.float64)@w.astype(np.float64).T+arrays[2]
    np.testing.assert_array_equal(accumulator,accumulator.astype(np.float32).astype(np.float64))
    yref=R(accumulator)
    g=R(2*yref)
    if a==2:
        # db's cast and FP32-sum adjoints broadcast the BF16 direction.
        u=np.broadcast_to(direction,yref.shape).copy()
    elif a==0:
        u=_bf16_dot(direction.reshape(flat.shape),w.T,32,32)
    else:
        u=_bf16_dot(flat,direction.T,32,32)
    tangent=R(2*u)
    reference=(_bf16_dot(tangent,w,32,32).reshape(arrays[0].shape) if b==0 else
               _bf16_dot(tangent.T,flat,32,32) if b==1 else _sum(tangent))
    firstref=(_bf16_dot(g,w,32,32).reshape(arrays[0].shape) if a==0 else
              _bf16_dot(g.T,flat,32,32) if a==1 else _sum(g))
    values=tuple(_tensor(v,True) for v in arrays)
    with torch.autocast('cuda',dtype=torch.bfloat16) if amp else nullcontext():
        y=torch.nn.functional.linear(*values)
        loss=y.float().square().sum()
    np.testing.assert_array_equal(_host(y),yref.reshape(2,3,128))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=True
    before=len(strict_spy)
    with tensor_frontend(type(values[0]),like=values[0],default_placement=False):
        state=_state()
        first=torch.autograd.grad(loss,values[a],create_graph=True)[0]
        assert _state()==state
        mixed=torch.autograd.grad((first*_tensor(direction)).sum(),values[b])[0]
        assert _state()==state
    _check(first,firstref)
    _check(mixed,reference)
    if a==0 or b==0:
        assert len(strict_spy)>before
