"""Proposed 14-case CUDA BF16 SiLU training tests, no external assets.
Independent NumPy F64 analytic oracle; unchanged F32/BF16 tolerances.
"""
import importlib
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
    return importlib.import_module('jittor.backends.cuda.kernels.nn.silu_training_cuda')


def _state():
    raw=tuple(jt.core._get_float32_precision())
    try:factory=type(jt.core.meta_empty((1,),'float32'))
    finally:jt.core._reset_float32_precision(raw)
    return raw,factory,int(jt.flags.amp_reg),bool(torch.is_grad_enabled()),str(torch.get_default_device()),str(torch.get_default_dtype()),bool(torch.is_autocast_enabled('cuda'))


@pytest.fixture(autouse=True)
def _runtime():
    if not capability.check_accelerator('cuda',backend=jt).enabled:pytest.skip('CUDA required; not acceptance')
    assert hasattr(torch,'_torch_compat_install_context')
    initial=jt.core.backend_fallback_count()
    yield
    assert jt.core.backend_fallback_count()==initial


def _tensor(a,dtype=torch.float32,grad=False):
    v=torch.tensor(a,dtype=dtype,device='cuda:0')
    v.requires_grad_(True);v.requires_grad_(grad)
    assert bool(v.requires_grad)==grad
    return v


def _host(v,dtype):
    assert v.dtype==dtype and str(v.device)=='cuda:0'
    v.sync();assert v.location()=='device'
    a=v.detach().float().cpu().contiguous().numpy().copy();assert np.isfinite(a).all()
    return a


def _close(a,b,half=False):
    assert np.isfinite(b).all() and np.count_nonzero(b) and np.count_nonzero(a)
    np.testing.assert_allclose(a,b,rtol=.016 if half else 1.3e-6,atol=1e-5)


def _reference(x):
    x=np.asarray(x,np.float64);s=1/(1+np.exp(-x))
    first=s*(1+x*(1-s))
    second=s*(1-s)*(2+x*(1-2*s))
    return x*s,first,second


@pytest.mark.parametrize('primitive',('opmath','gradient'))
def test_fp32_primitive_first_and_nonzero_mixed_hvp(primitive):
    b=_backend();a=np.linspace(-2,2,3*128,dtype=np.float32).reshape(3,128)
    g=np.linspace(.25,1.25,a.size,dtype=np.float32).reshape(a.shape)
    u=np.cos(np.arange(a.size,dtype=np.float64)/17).reshape(a.shape).astype(np.float32)
    x=_tensor(a,grad=True);dy=_tensor(g,grad=True);up=_tensor(u)
    yref,dref,ddref=_reference(a)
    with tensor_frontend(type(x),like=x,default_placement=False),jt.flag_scope(amp_reg=0):
        state=_state()
        if primitive=='opmath':
            y=b._SiluOpmath.apply(x)
            gx=torch.autograd.grad(y,x,grad_outputs=dy,create_graph=True)[0]
            hx,hg=torch.autograd.grad((gx*up).sum(),(x,dy))
            _close(_host(y,torch.float32),yref)
        else:
            gx=b._SiluGradient.apply(x,dy)
            hx,hg=torch.autograd.grad((gx*up).sum(),(x,dy))
        assert _state()==state
    _close(_host(gx,torch.float32),g*dref)
    _close(_host(hx,torch.float32),u*g*ddref)
    _close(_host(hg,torch.float32),u*dref)


@pytest.mark.parametrize('route',('module','functional'))
@pytest.mark.parametrize('forward_amp,backward_amp',((False,False),(True,False),(True,True)))
def test_bf16_cold_hot_route_and_backward_context(route,forward_amp,backward_amp,monkeypatch):
    b=_backend();seen=[];original=b._SiluOpmath.execute
    def execute(self,value):
        seen.append((tuple(value.shape),str(value.dtype),int(jt.flags.amp_reg)))
        assert str(value.dtype).replace('torch.','')=='float32'
        return original(self,value)
    monkeypatch.setattr(b._SiluOpmath,'execute',execute)
    a=R(np.linspace(-3,3,4*128,dtype=np.float32).reshape(4,128))
    dy=R(np.linspace(.25,1.25,a.size,dtype=np.float32).reshape(a.shape))
    yr,dr,_=_reference(a);yr=R(yr);gr=R(dy.astype(np.float64)*dr)
    m=torch.nn.SiLU();call=m if route=='module' else torch.nn.functional.silu
    prior=None
    # First call cold; remaining iterations exercise published/hot dispatch.
    for repetition in range(3):
        x=_tensor(a,torch.bfloat16,True)
        with torch.autocast('cuda',dtype=torch.bfloat16) if forward_amp else nullcontext():
            with tensor_frontend(type(x),like=x,default_placement=False):
                state=_state();before=len(seen);y=call(x)
                assert len(seen)>before and _state()==state
        with torch.autocast('cuda',dtype=torch.bfloat16) if backward_amp else nullcontext():
            with tensor_frontend(type(x),like=x,default_placement=False):
                state=_state();dx=torch.autograd.grad(y,x,grad_outputs=_tensor(dy,torch.bfloat16))[0]
                assert _state()==state
        current=(_host(y,torch.bfloat16),_host(dx,torch.bfloat16))
        _close(current[0],yr,True);_close(current[1],gr,True)
        if prior is not None:
            for actual,first in zip(current,prior):np.testing.assert_array_equal(actual,first)
        else:prior=current
    assert not getattr(m,'_forward_hooks',{})


@pytest.mark.parametrize('boundary',('float32','float16','frozen','no_grad','strided','fp16_amp'))
def test_new_training_selector_exclusions(boundary):
    b=_backend();a=np.ones((4,256),np.float32)
    dtype=torch.float32 if boundary=='float32' else torch.float16 if boundary=='float16' else torch.bfloat16
    x=_tensor(a,dtype,True)
    if boundary=='frozen':x.requires_grad_(False)
    elif boundary=='strided':x.sync();x=x[:,::2];assert not x.is_contiguous()
    with torch.no_grad() if boundary=='no_grad' else nullcontext():
        with torch.autocast('cuda',dtype=torch.float16 if boundary=='fp16_amp' else torch.bfloat16):
            assert not b._supports_silu_training(x)
