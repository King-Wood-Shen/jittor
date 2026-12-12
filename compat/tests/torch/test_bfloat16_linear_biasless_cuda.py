"""Public Torch BF16 biasless Linear masks and deferred autocast adjoints."""
from contextlib import nullcontext
import itertools
from pathlib import Path
import sys

import numpy as np
import pytest
import jittor as jt
import torch
from _helpers import capability
from _helpers.precision_reference import round_bfloat16 as _bf16

pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def _preserve_frontend_policy():
    if not capability.check_accelerator('cuda',backend=jt).enabled:
        pytest.skip('CUDA runtime required')
    assert hasattr(torch,'_torch_compat_install_context'), 'Run this file in Torch frontend mode'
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


def _canonical_route():
    public = torch.nn.functional.linear
    owner = sys.modules[public.__module__]
    context = owner.get_install_context(owner.jt)
    delegate = context.state['nn_functional_native']['_jt_linear']
    entry = delegate.__globals__['_lt_linear_cuda']
    route = sys.modules[entry.__module__]
    assert route.lt_linear_cuda is entry
    assert Path(route.__file__).name == 'lt_linear_cuda.py'
    return route


def _frontend_state():
    import contextvars
    raw = tuple(jt.core._get_float32_precision())
    try:
        factory_type = type(jt.core.meta_empty((1,), 'float32'))
    finally:
        # Generated factory bindings can refresh precision from the selected
        # frontend; observation must restore the raw precision it sampled.
        jt.core._reset_float32_precision(raw)
    return (raw,factory_type,int(jt.flags.amp_reg),
            {var.name:id(value) for var,value in contextvars.copy_context().items()
             if var.name in ('jittor.tensor_frontend','jittor.tensor_placement')},
            str(torch.get_default_dtype()),str(torch.get_default_device()),bool(torch.is_grad_enabled()))


@pytest.mark.parametrize('mask',tuple(itertools.product((False,True),repeat=2)))
@pytest.mark.parametrize('bf16_autocast',(False,True))
def test_public_biasless_linear_reversible_masks_and_deferred_backward(mask,bf16_autocast,monkeypatch):
    from jittor.compat.torch.frontend import tensor_frontend
    route = _canonical_route()
    rng = np.random.RandomState(253925)
    values = (rng.randint(-2,3,(2,3,512)).astype(np.float32)/32,
              rng.randint(-2,3,(128,512)).astype(np.float32)/32)
    tensors = []
    for value,needed in zip(values,mask):
        tensor = torch.tensor(value,dtype=torch.bfloat16,device='cuda:0')
        tensor.requires_grad_(True)
        assert tensor.requires_grad and tensor.grad is None
        tensor.requires_grad_(needed)
        assert tensor.requires_grad is needed and tensor.grad is None
        tensor.sync()
        tensors.append(tensor)
    x,w = tensors
    calls = []
    cls = route._FullReductionBf16BiaslessLinear
    execute0 = cls.execute
    class ObservedOps:
        def __init__(self,ops): self.original = ops
        def __getattr__(self,name): return getattr(self.original,name)
        def cublas_matmul(self,*args,**kwargs):
            assert not kwargs and len(args) == 5
            calls.append(dict(trans_a=bool(args[2]),trans_b=bool(args[3]),
                              fp32_output=bool(args[4]),policy=int(jt.core.bf16_reduction_state()),
                              amp=int(jt.flags.amp_reg)))
            return self.original.cublas_matmul(*args,**kwargs)
    def execute(context,*args):
        output = execute0(context,*args)
        context.cublas_ops = ObservedOps(context.cublas_ops)
        return output
    with monkeypatch.context() as patch:
        patch.setattr(cls,'execute',execute)
        with torch.autocast('cuda',dtype=torch.bfloat16) if bf16_autocast else nullcontext():
            if bf16_autocast:
                assert torch.is_autocast_enabled('cuda') and jt.flags.amp_reg == 64
            with tensor_frontend(type(x),like=x,default_placement=False):
                assert jt.core.bf16_reduction_state() == 1
                assert route._supports_full_reduction_bf16_biasless(x,w)
                actual = torch.nn.functional.linear(x,w,None)
                assert actual is not None
    assert isinstance(actual,torch.Tensor) and actual.dtype == torch.bfloat16
    assert str(actual.device) == 'cuda:0' and actual.requires_grad is any(mask)
    assert tuple(actual.shape) == (2,3,128)
    dy = rng.randint(-2,3,actual.shape).astype(np.float32)/16
    loss = (actual.float()*torch.tensor(dy,device='cuda:0',dtype=torch.float32)).sum()
    # Public flag changes AFTER graph construction and after leaving BF16 AMP.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    # Observe dX and natural-layout dW through distinct raw entry points; retain the classic spy as a negative control.
    lt_calls = []
    lt_forward = route._lt_linear_biasless_forward
    dw_forward = route._lt_bf16_weight_adjoint_forward
    def observed_lt(grad, weight):
        lt_calls.append(dict(input_shape=tuple(grad.shape),weight_shape=tuple(weight.shape),
                             policy=int(jt.core.bf16_reduction_state()),amp=int(jt.flags.amp_reg),kind='linear'))
        return lt_forward(grad,weight)
    def observed_dw(grad, x):
        lt_calls.append(dict(input_shape=tuple(grad.shape),weight_shape=tuple(x.shape),
                             policy=int(jt.core.bf16_reduction_state()),amp=int(jt.flags.amp_reg),kind='weight'))
        return dw_forward(grad,x)
    with monkeypatch.context() as patch:
        patch.setattr(route,'_lt_linear_biasless_forward',observed_lt)
        patch.setattr(route,'_lt_bf16_weight_adjoint_forward',observed_dw)
        # A non-native caller frontend makes a leaked native scope observable.
        with tensor_frontend(type(x),like=x,default_placement=False):
            before = _frontend_state()
            assert before[1] is type(x), 'Native factory failed to observe Torch frontend'
            if any(mask):
                loss.backward()
            assert _frontend_state() == before
    dx_calls = [c for c in lt_calls
                if c['kind'] == 'linear']
    dw_calls = [c for c in lt_calls
                if c['kind'] == 'weight']
    assert len(dx_calls) == int(mask[0]), 'Frozen or missing strict Lt input adjoint'
    assert len(dw_calls) == int(mask[1]), 'Frozen or missing natural-layout strict Lt weight adjoint'
    assert len(lt_calls) == len(dx_calls) + len(dw_calls), 'Unexpected backward Lt route'
    assert all((c['input_shape'],c['weight_shape']) == ((2,3,128),(512,128)) for c in dx_calls)
    assert all((c['input_shape'],c['weight_shape']) == ((6,128),(6,512)) for c in dw_calls)
    assert all(c['policy'] == 1 and c['amp'] == 0 for c in lt_calls)
    np.testing.assert_array_equal(actual.detach().float().cpu().numpy(),
                                  _bf16(values[0].astype(np.float64)@values[1].astype(np.float64).T))
    d = _bf16(dy).astype(np.float64)
    references = (_bf16(d@values[1].astype(np.float64)),
                  _bf16(d.reshape(-1,128).T@values[0].reshape(-1,512).astype(np.float64)))
    for needed,tensor,reference in zip(mask,tensors,references):
        if not needed:
            assert tensor.grad is None, 'Frozen tensor unexpectedly acquired a gradient'
        else:
            assert tensor.grad is not None and tensor.grad.dtype == torch.bfloat16
            assert tuple(tensor.grad.shape) == tuple(tensor.shape) and str(tensor.grad.device) == 'cuda:0'
            found = tensor.grad.detach().float().cpu().numpy()
            np.testing.assert_allclose(found,reference,rtol=.016,atol=1e-5)
    assert calls == [], 'Strict input/weight adjoints unexpectedly used the outer classic GEMM handle'
