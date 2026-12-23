"""CUDA BF16 frozen-affine training RMS; no external model assets.
Primitive API: OrderedMean.apply(F32 x) last-dim/keepdim;
DirectRsqrt.apply(F32 positive x). All numerical references are NumPy-only.
"""
import sys
from contextlib import nullcontext
import numpy as np
import pytest
import torch
import jittor as jt
from _helpers import capability
from _helpers.precision_reference import round_bfloat16 as R
from jittor.compat.torch.frontend import tensor_frontend

pytestmark=pytest.mark.cuda


def _backend():
    from jittor.backends.cuda.kernels.nn.rms_norm_training_cuda import _rms_norm_training_cuda
    return sys.modules[_rms_norm_training_cuda.__module__]


def _state():
    raw=tuple(jt.core._get_float32_precision())
    try:factory=type(jt.core.meta_empty((1,),'float32'))
    finally:jt.core._reset_float32_precision(raw)
    return (raw,factory,int(jt.flags.amp_reg),bool(torch.is_grad_enabled()),
            str(torch.get_default_device()),str(torch.get_default_dtype()),
            bool(torch.is_autocast_enabled('cuda')),str(torch.get_autocast_dtype('cuda')),
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)


@pytest.fixture(autouse=True)
def _runtime():
    if not capability.check_accelerator('cuda',backend=jt).enabled:
        pytest.skip('CUDA unavailable; skipped is not acceptance')
    assert hasattr(torch,'_torch_compat_install_context')
    p=torch.backends.cuda.matmul
    saved=(p.allow_bf16_reduced_precision_reduction,p.allow_bf16_reduced_precision_reduction_split_k)
    precision=torch.get_float32_matmul_precision();fallback=jt.core.backend_fallback_count()
    try:
        torch.set_float32_matmul_precision('highest');p.allow_bf16_reduced_precision_reduction=False
        yield
    finally:
        p.allow_bf16_reduced_precision_reduction=saved
        torch.set_float32_matmul_precision(precision)
    assert jt.core.backend_fallback_count()==fallback


def _tensor(a,dtype=torch.bfloat16,requires_grad=False):
    t=torch.tensor(a,dtype=dtype,device='cuda:0')
    t.requires_grad_(True);t.requires_grad_(requires_grad)
    assert bool(t.requires_grad)==requires_grad
    return t


def _host(t,dtype):
    assert t.dtype==dtype and str(t.device)=='cuda:0'
    t.sync();assert t.location()=='device'
    a=t.detach().float().cpu().contiguous().numpy().copy();assert np.isfinite(a).all()
    return a


def _nonzero_close(actual,reference,rtol,atol):
    assert np.isfinite(reference).all() and np.count_nonzero(reference)
    assert np.isfinite(actual).all() and np.count_nonzero(actual)
    np.testing.assert_allclose(actual,reference,rtol=rtol,atol=atol)


@pytest.mark.parametrize('primitive',('mean','rsqrt'))
def test_primitive_nonzero_first_and_second_derivative(primitive):
    b=_backend();a=np.linspace(.5,1.5,2*128,dtype=np.float32).reshape(2,128)
    v=np.cos(np.arange(a.size,dtype=np.float64)).reshape(a.shape).astype(np.float32)/8
    x=_tensor(a,torch.float32,True);direction=_tensor(v,torch.float32)
    with tensor_frontend(type(x),like=x,default_placement=False),jt.flag_scope(amp_reg=0):
        before=_state()
        if primitive=='mean':
            y=b._OrderedBf16Mean.apply(x)
            assert tuple(y.shape)==(2,1)
            ref=a.astype(np.float64).mean(-1,keepdims=True)
            gx=np.broadcast_to(2*ref/128,a.shape)
            hx=np.broadcast_to(2*v.astype(np.float64).mean(-1,keepdims=True)/128,a.shape)
        else:
            y=b._DirectBf16Rsqrt.apply(x)
            ref=1/np.sqrt(a.astype(np.float64))
            # loss=sum(rsqrt(x)^2)=sum(1/x), independent analytic HVP.
            gx=-1/a.astype(np.float64)**2;hx=2*v.astype(np.float64)/a.astype(np.float64)**3
        first=torch.autograd.grad(y.square().sum(),x,create_graph=True)[0]
        second=torch.autograd.grad((first*direction).sum(),x)[0]
        assert _state()==before
    np.testing.assert_allclose(_host(y,torch.float32),ref,rtol=1.3e-6,atol=1e-5)
    _nonzero_close(_host(first,torch.float32),gx,1.3e-6,1e-5)
    _nonzero_close(_host(second,torch.float32),hx,1.3e-6,1e-5)


@pytest.mark.parametrize('amp',(False,True))
@pytest.mark.parametrize('shape',((1,27,896),(2,128),(1,132),(128,1024)))
def test_real_module_twenty_repeats_and_state(amp,shape,monkeypatch):
    class FrozenAffineRMSNorm(torch.nn.Module):
        def __init__(self,hidden,eps):
            super().__init__();self.variance_epsilon=eps
            self.weight=torch.nn.Parameter(torch.ones(hidden))
        def forward(self,x):
            dtype=x.dtype;wide=x.float()
            return self.weight*(wide*torch.rsqrt(wide.pow(2).mean(-1,keepdim=True)+self.variance_epsilon)).to(dtype)
    b=_backend();calls=[];assert callable(b._bfloat16_rms_norm_training_cuda)
    # Spy the implementation body without changing canonical selector identity.
    mean_original=b._OrderedBf16Mean.execute
    def mean_execute(self,value):
        calls.append(tuple(value.shape))
        return mean_original(self,value)
    monkeypatch.setattr(b._OrderedBf16Mean,'execute',mean_execute)
    rng=np.random.RandomState(257234)
    a=R(rng.normal(0,.5,shape).astype(np.float32))
    gamma=R(rng.uniform(.75,1.25,(shape[-1],)).astype(np.float32))
    dy=R(rng.normal(0,.25,a.shape).astype(np.float32))
    af=a.astype(np.float64);gf=gamma.astype(np.float64)
    r=1/np.sqrt(np.mean(af*af,axis=-1,keepdims=True)+1e-6)
    # Independent rounded affine boundary: incoming d(normalized_BF16)
    # is BF16(dy*gamma), then FP32 statistic/normalization adjoints.
    g=R(dy*gamma).astype(np.float64)
    yref=R(R(af*r)*gamma)
    dxref=R(r*g-af*r**3*np.mean(af*g,axis=-1,keepdims=True))
    m=FrozenAffineRMSNorm(shape[-1],eps=1e-6).to(device='cuda:0',dtype=torch.bfloat16)
    with torch.no_grad():m.weight.copy_(_tensor(gamma))
    m.weight.requires_grad_(True);m.weight.requires_grad_(False);m.train()
    first=None
    for i in range(20):
        x=_tensor(a,requires_grad=True)
        with torch.autocast('cuda',dtype=torch.bfloat16) if amp else nullcontext():
            assert b._supports_bfloat16_rms_training(x,m.weight,1e-6)
            with tensor_frontend(type(x),like=x,default_placement=False):
                state=_state();count=len(calls);y=m(x);assert len(calls)>count
                assert _state()==state
        assert int(jt.flags.amp_reg)==0
        with tensor_frontend(type(x),like=x,default_placement=False):
            state=_state();dx=torch.autograd.grad(y,x,grad_outputs=_tensor(dy))[0]
            assert _state()==state
        saved=(_host(y,torch.bfloat16),_host(dx,torch.bfloat16))
        if first is None:first=saved
        else:
            for value,prior in zip(saved,first):np.testing.assert_array_equal(value,prior)
        _nonzero_close(saved[0],yref,.016,1e-5)
        _nonzero_close(saved[1],dxref,.016,1e-5)
        assert m.weight.grad is None


@pytest.mark.parametrize('mask',((False,False),(False,True),(True,False),(True,True)))
def test_only_frozen_gamma_training_mask_admitted(mask):
    b=_backend();x=_tensor(np.ones((2,128),np.float32),requires_grad=mask[0]);g=_tensor(np.ones(128,np.float32),requires_grad=mask[1])
    with torch.autocast('cuda',dtype=torch.bfloat16):
        assert bool(b._supports_bfloat16_rms_training(x,g,1e-6))==(mask==(True,False))


@pytest.mark.parametrize('boundary',('float32','mixed','strided_x','strided_gamma','epsilon','fp16_amp','large_hidden'))
def test_new_branch_exclusions(boundary):
    b=_backend();x=_tensor(np.ones((2,256),np.float32),requires_grad=True);g=_tensor(np.ones(256,np.float32));eps=1e-6
    if boundary=='large_hidden':x=_tensor(np.ones((2,4096),np.float32),requires_grad=True);g=_tensor(np.ones(4096,np.float32))
    elif boundary=='float32':x=x.float();g=g.float()
    elif boundary=='mixed':g=g.float()
    elif boundary=='strided_x':x.sync();x=x[:,::2];g=_tensor(np.ones(128,np.float32));assert not x.is_contiguous()
    elif boundary=='strided_gamma':g.sync();g=g[::2];x=_tensor(np.ones((2,128),np.float32),requires_grad=True);assert not g.is_contiguous()
    elif boundary=='epsilon':eps=float('nan')
    with torch.autocast('cuda',dtype=torch.float16 if boundary=='fp16_amp' else torch.bfloat16):
        assert not b._supports_bfloat16_rms_training(x,g,eps)


@pytest.mark.parametrize('kind',('sum','scale'))
def test_scale_adjoint_and_ordered_sum_nonzero_hvp(kind):
    b=_backend();a=np.linspace(.5,1.5,256,dtype=np.float32).reshape(2,128)
    r=np.array([[.7],[1.2]],dtype=np.float32)
    vx=np.sin(np.arange(256)).astype(np.float32).reshape(a.shape)/8
    vr=np.array([[.125],[-.25]],np.float32)
    x=_tensor(a,torch.float32,True);inv=_tensor(r,torch.float32,True)
    af,rf,vf,wf=(z.astype(np.float64) for z in [a,r,vx,vr])
    with tensor_frontend(type(x),like=x,default_placement=False),jt.flag_scope(amp_reg=0):
        if kind=='sum':
            y=b._OrderedBf16Sum.apply(x)
            gx,=torch.autograd.grad(y.square().sum(),x,create_graph=True)
            hx,=torch.autograd.grad((gx*_tensor(vx,torch.float32)).sum(),x)
            values=[gx,hx]
            refs=[np.broadcast_to(2*af.sum(-1,keepdims=True),a.shape),np.broadcast_to(2*vf.sum(-1,keepdims=True),a.shape)]
        else:
            y=b._Bfloat16RmsScale.apply(x,inv)
            gx,gr=torch.autograd.grad(y.square().sum(),(x,inv),create_graph=True)
            h=torch.autograd.grad((gx*_tensor(vx,torch.float32)).sum()+(gr*_tensor(vr,torch.float32)).sum(),(x,inv))
            values=[gx,gr,*h]
            refs=[2*af*rf**2,2*rf*(af**2).sum(-1,keepdims=True),2*rf**2*vf+4*af*rf*wf,4*rf*(af*vf).sum(-1,keepdims=True)+2*(af**2).sum(-1,keepdims=True)*wf]
        for value,reference in zip(values,refs):
            _nonzero_close(_host(value,torch.float32),reference,1.3e-6,1e-5)


def test_square_direct_nonzero_mixed_hvp():
    b=_backend();a=np.linspace(-2.,2.,256,dtype=np.float32).reshape(2,128)
    g=np.linspace(.25,1.25,256,dtype=np.float32).reshape(a.shape)
    v=np.cos(np.arange(256)).astype(np.float32).reshape(a.shape)
    x=_tensor(a,torch.float32,True);dy=_tensor(g,torch.float32,True)
    with tensor_frontend(type(x),like=x,default_placement=False),jt.flag_scope(amp_reg=0):
        before=_state();y=b._Bfloat16RmsSquare.apply(x)
        first,=torch.autograd.grad(y,x,grad_outputs=dy,create_graph=True)
        hx,hg=torch.autograd.grad((first*_tensor(v,torch.float32)).sum(),(x,dy))
        assert _state()==before
    af,gf,vf=(z.astype(np.float64) for z in [a,g,v])
    np.testing.assert_allclose(_host(y,torch.float32),af*af,rtol=1.3e-6,atol=1e-5)
    for actual,gold in [(first,2*gf*af),(hx,2*gf*vf),(hg,2*af*vf)]:
        _nonzero_close(_host(actual,torch.float32),gold,1.3e-6,1e-5)


@pytest.mark.parametrize("width", [128, 2048])
@pytest.mark.parametrize("amp", [False, True])
def test_ordered_half_frozen_rms(monkeypatch, width, amp):
    backend = _backend()
    rng = np.random.default_rng(1448)
    a = rng.normal(size=(17, width)).astype(np.float16)
    g = rng.normal(size=width).astype(np.float16)
    v = rng.normal(size=a.shape).astype(np.float16)
    x = _tensor(a, torch.float16, True)
    w = _tensor(g, torch.float16)
    with jt.flag_scope(amp_reg=0):
        monkeypatch.delenv("JITTOR_TORCH_ORDERED_FP16_RMS", raising=False)
        assert not backend._supports_float16_rms_training(x, w)
        monkeypatch.setenv("JITTOR_TORCH_ORDERED_FP16_RMS", "1")
        with jt.flag_scope(amp_reg=jt.amp_flags.prefer_bfloat16):
            assert not backend._supports_float16_rms_training(x, w)
        assert not backend._supports_float16_rms_training(x, _tensor(g, torch.float16, True))
        from jittor._runtime.dispatch import try_dispatch
        with torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext():
            assert int(jt.flags.amp_reg) == (int(jt.amp_flags.prefer16) if amp else 0)
            assert backend._supports_float16_rms_training(x, w)
            with tensor_frontend(type(x), like=x, default_placement=False):
                y = try_dispatch("nn.rms_norm.training", x, w, 1e-5)
            assert int(jt.flags.amp_reg) == (int(jt.amp_flags.prefer16) if amp else 0)
        assert y is not None
        y.backward(_tensor(v, torch.float16))
        actual = _host(y, torch.float16)
        gradient = _host(x.grad, torch.float16)
    wide = a.astype(np.float64)
    inv = (np.mean(wide**2, axis=-1, keepdims=True) + 1e-5)**-0.5
    upstream = (v * g).astype(np.float64)
    expected = upstream * inv - wide * inv**3 * (wide * upstream).mean(-1, keepdims=True)
    _nonzero_close(actual, (wide * inv).astype(np.float16) * g, 2e-3, 2e-5)
    _nonzero_close(gradient, expected, 2e-3, 2e-5)


@pytest.mark.parametrize("amp", [False, True])
def test_ordered_half_reentrant_forward(monkeypatch, amp):
    backend = _backend()
    rng = np.random.default_rng(1520)
    x = _tensor(rng.normal(size=(17, 2048)).astype(np.float16), torch.float16, True)
    w = _tensor(rng.normal(size=2048).astype(np.float16), torch.float16)
    from jittor._runtime.dispatch import try_dispatch
    with jt.flag_scope(amp_reg=0), tensor_frontend(type(x), like=x, default_placement=False):
        with torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext():
            monkeypatch.delenv("JITTOR_TORCH_ORDERED_FP16_RMS", raising=False)
            with torch.no_grad():
                assert not backend._supports_float16_rms_training(x, w)
            monkeypatch.setenv("JITTOR_TORCH_ORDERED_FP16_RMS", "1")
            with torch.no_grad():
                first = try_dispatch("nn.rms_norm.training", x, w, 1e-5)
                assert first is not None and not first.requires_grad
            replay = try_dispatch("nn.rms_norm.training", x, w, 1e-5)
            assert replay is not None and replay.requires_grad
        np.testing.assert_array_equal(_host(first, torch.float16), _host(replay, torch.float16))
