"""Explicit BF16 biasless Lt forwards preserve native adjoints and AMP scope."""
import importlib
import itertools

import numpy as np
import pytest
from _helpers import capability
from _helpers.runtime_policy import bf16_reduction_policy as _policy
from _helpers.precision_reference import round_bfloat16 as _bf16

pytestmark = pytest.mark.cuda


def _runtime():
    import jittor as jt
    from jittor._runtime.backend_libraries import get_library_ops
    if not capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime required')
    ops = get_library_ops('cublas', load=True)
    assert ops is not None
    route = importlib.import_module('jittor.backends.cuda.kernels.cublas.lt_linear_cuda')
    return jt, route, ops


def _values(shape, dyadic=False):
    rng = np.random.RandomState(253925)
    k = shape[-1]
    if dyadic:
        x = np.zeros(shape, np.float32)
        w = np.zeros((128, k), np.float32)
        x[..., :8] = rng.randint(-1, 2, shape[:-1]+(8,)) / 32
        w[:, :8] = rng.randint(-1, 2, (128, 8)) / 32
        return x, w
    return _bf16(rng.normal(0,.2,shape)), _bf16(rng.normal(0,.1,(128,k)))


def _tensors(jt, values, mask, dtype='bfloat16'):
    result = []
    for value, trainable in zip(values, mask):
        tensor = jt.array(value).cast(dtype).to_device(0)
        tensor.start_grad() if trainable else tensor.stop_grad()
        tensor.sync()
        assert tensor.location() == 'device' and tensor.device_id == 0
        result.append(tensor)
    return tuple(result)


def _host(value):
    value.sync()
    assert value.location() == 'device' and value.device_id == 0
    assert str(value.dtype).replace('torch.','') == 'bfloat16'
    found = value.float32().numpy()
    assert np.isfinite(found).all()
    return found


@pytest.mark.parametrize('shape', ((32,128), (2,3,512)))
@pytest.mark.parametrize('mask', tuple(itertools.product((False,True),repeat=2)))
@pytest.mark.parametrize('strided_dy', (False, True))
def test_biasless_masks_shapes_and_external_cotangent(shape, mask, strided_dy):
    jt, route, ops = _runtime()
    values = _values(shape)
    fallback = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1,amp_reg=0), _policy(jt,1):
        x,w = _tensors(jt,values,mask)
        assert route._supports_full_reduction_bf16_biasless(x,w)
        actual = route.lt_linear_biasless_cuda(x,w)
        assert actual is not None
        with jt.no_grad():
            frozen = route.lt_linear_biasless_cuda(x,w)
        np.testing.assert_array_equal(_host(actual),_host(frozen))
        if any(mask):
            shape_y = tuple(actual.shape)
            dy = np.random.RandomState(253926).randint(-3,4,shape_y).astype(np.float32)/16
            if strided_dy:
                dy_backing = np.zeros(shape_y[:-1]+(shape_y[-1]*2,),np.float32)
                dy_backing[...,::2] = dy
                device_backing = jt.array(dy_backing).to_device(0)
                device_backing.sync()
                cot = device_backing[...,::2]
                assert not cot._storage_is_contiguous()
                assert cot._storage_strides()[-1] == 2
                np.testing.assert_array_equal(cot.numpy(),dy)
                assert cot.location() == 'device'
            else:
                cot = jt.array(dy)
            class ExternalCotangent(jt.Function):
                def execute(self,value):
                    return value.float32().sum()
                def grad(self,unused):
                    # Deliver the actual strided FP32 cotangent directly to
                    # the Linear callback, not a product whose fuser may
                    # materialize a contiguous gradient first.
                    return cot
            targets = [v for v,wanted in zip((x,w),mask) if wanted]
            got = jt.grad(ExternalCotangent.apply(actual),targets,retain_graph=True)
            old_x,old_w = _tensors(jt,values,mask)
            old = ops.cublas_matmul(old_x,old_w,False,True,False)
            expected = jt.grad(ExternalCotangent.apply(old),[v for v,wanted in zip((old_x,old_w),mask) if wanted],retain_graph=True)
            d = _bf16(dy).astype(np.float64)
            ref = (_bf16(d@values[1].astype(np.float64)),
                   _bf16(d.reshape(-1,128).T@values[0].reshape(-1,shape[-1]).astype(np.float64)))
            for index,new,prior in zip((i for i,v in enumerate(mask) if v),got,expected):
                assert tuple(new.shape) == tuple(values[index].shape)
                np.testing.assert_allclose(_host(new),_host(prior),rtol=.016,atol=1e-5)
                np.testing.assert_allclose(_host(new),ref[index],rtol=.016,atol=1e-5)
    assert jt.core.backend_fallback_count() == fallback


@pytest.mark.parametrize('nonlinear',(False,True))
@pytest.mark.parametrize('first,second',((0,1),(1,0)))
def test_biasless_mixed_hvp_with_exact_forward_guard(nonlinear,first,second):
    jt,route,ops = _runtime()
    values = _values((2,3,512),dyadic=True)
    exact = values[0].astype(np.float64)@values[1].astype(np.float64).T
    np.testing.assert_array_equal(exact,_bf16(exact).astype(np.float64))
    dy = np.random.RandomState(253927).randint(-2,3,exact.shape).astype(np.float32)/16
    seed = np.random.RandomState(253928).randint(-2,3,values[first].shape).astype(np.float32)/16
    fallback = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1,amp_reg=0),_policy(jt,1):
        def evaluate(new):
            args = _tensors(jt,values,(True,True))
            out = route.lt_linear_biasless_cuda(*args) if new else ops.cublas_matmul(*args,False,True,False)
            assert out is not None
            wide = out.float32()
            grad = jt.grad(((wide.sqr() if nonlinear else wide)*jt.array(dy)).sum(),args[first],retain_graph=True)
            hvp = jt.grad((grad.float32()*jt.array(seed)).sum(),args[second],retain_graph=True)
            return out,grad,hvp
        new,old = evaluate(True),evaluate(False)
        np.testing.assert_array_equal(_host(new[0]),_host(old[0]))
        assert np.any(_host(old[2]) != 0)
        for actual,expected in zip(new[1:],old[1:]):
            np.testing.assert_allclose(_host(actual),_host(expected),rtol=.016,atol=1e-5)
    assert jt.core.backend_fallback_count() == fallback


@pytest.mark.parametrize('mask',tuple(itertools.product((False,True),repeat=2)))
def test_biasless_real_bf16_autocast_exit_and_deferred_policy(mask):
    jt,route,ops = _runtime()
    # This is the actual context manager exported by torch.autocast in the
    # frontend, not a synthetic flag_scope(amp_reg=64).
    from jittor.compat.torch.amp import autocast, autocast_is_enabled
    values = _values((2,3,512),dyadic=True)
    fallback = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1,amp_reg=0):
        entry = tuple(jt.core._get_float32_precision())
        with _policy(jt,1):
            x,w = _tensors(jt,values,mask)
            with autocast('cuda',dtype='bfloat16'):
                assert autocast_is_enabled('cuda') and jt.flags.amp_reg == 64
                assert route.compute_dtype_name(x,w) == 'bfloat16'
                assert route._supports_full_reduction_bf16_biasless(x,w)
                out = route.lt_linear_biasless_cuda(x,w)
            assert jt.flags.amp_reg == 0 and not autocast_is_enabled('cuda')
        # Leave forward precision/autocast, change the current policy, then
        # build/execute native adjoints. Their captured precision must survive.
        with _policy(jt,0):
            before = tuple(jt.core._get_float32_precision())
            exact = _bf16(values[0].astype(np.float64)@values[1].astype(np.float64).T)
            np.testing.assert_array_equal(_host(out),exact)
            if any(mask):
                grads = jt.grad(out.float32().sum(),[v for v,wanted in zip((x,w),mask) if wanted],retain_graph=True)
                for index,gradient in zip((i for i,wanted in enumerate(mask) if wanted),grads):
                    ref = (_bf16(np.broadcast_to(values[1].astype(np.float64).sum(0),values[0].shape)) if index==0
                           else _bf16(np.broadcast_to(values[0].astype(np.float64).reshape(-1,512).sum(0),(128,512))))
                    np.testing.assert_allclose(_host(gradient),ref,rtol=.016,atol=1e-5)
            assert tuple(jt.core._get_float32_precision()) == before and jt.flags.amp_reg == 0
        assert tuple(jt.core._get_float32_precision()) == entry
    assert jt.core.backend_fallback_count() == fallback


@pytest.mark.parametrize('boundary',('fp32','mixed','fp16_amp','prefer32','policy0','policy2','cpu','strided','small'))
def test_biasless_selector_rejects_unsupported_boundaries(boundary):
    jt,route,_ = _runtime()
    fallback = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1,amp_reg=0),_policy(jt,1):
        values = _values((32,128))
        x,w = _tensors(jt,values,(True,True))
        if boundary == 'fp32': x,w = x.float32(),w.float32()
        elif boundary == 'mixed': w = w.float32()
        elif boundary == 'strided':
            backing = np.zeros((values[0].shape[0],values[0].shape[1]*2),np.float32)
            backing[...,::2] = values[0]
            device_backing = jt.array(backing).bfloat16().to_device(0)
            device_backing.sync()
            x = device_backing[...,::2]
            assert not x._storage_is_contiguous() and x._storage_strides()[-1] == 2
            np.testing.assert_array_equal(_host(x),values[0])
        elif boundary == 'small': x = x[:1].contiguous()
        elif boundary == 'cpu':
            token = jt.core._set_construction_placement(0,0)
            try:
                with jt.flag_scope(use_cuda=0):
                    x,w = (jt.array(v).bfloat16() for v in values)
                    x.sync();w.sync()
                    assert x.placement_backend == w.placement_backend == 0
            finally: jt.core._restore_construction_placement(token)
        policy = 0 if boundary=='policy0' else 2 if boundary=='policy2' else 1
        amp = 2 if boundary=='fp16_amp' else 1 if boundary=='prefer32' else 0
        with jt.flag_scope(amp_reg=amp),_policy(jt,policy):
            assert not route._supports_full_reduction_bf16_biasless(x,w)
            if boundary == 'small':
                # Forward-size admission stays false, while an explicit
                # training dW now qualifies independently of that threshold.
                actual = route.lt_linear_biasless_cuda(x,w)
                assert actual is not None
                expected = _bf16(values[0][:1].astype(np.float64) @ values[1].astype(np.float64).T)
                np.testing.assert_array_equal(_host(actual),expected)
                with jt.no_grad():
                    assert route.lt_linear_biasless_cuda(x,w) is None
                frozen_weight = w.detach().stop_grad()
                assert frozen_weight.is_stop_grad() and not w.is_stop_grad()
                assert route.lt_linear_biasless_cuda(x,frozen_weight) is None
            else:
                assert route.lt_linear_biasless_cuda(x,w) is None
    assert jt.core.backend_fallback_count() == fallback


def test_biasless_adjoint_exception_restores_precision_and_amp(monkeypatch):
    jt,route,_ = _runtime()
    import contextvars
    class SentinelOps:
        def cublas_matmul(self,*args,**kwargs):
            assert jt.core.bf16_reduction_state() == 1 and jt.flags.amp_reg == 0
            raise RuntimeError('BIASLESS_NATIVE_ADJOINT_SCOPE_SENTINEL')
    cls = route._FullReductionBf16BiaslessLinear
    original = cls.execute
    contexts = []
    def execute(context,*args):
        result = original(context,*args)
        assert hasattr(context,'cublas_ops')
        contexts.append(context)
        return result
    def state():
        raw = tuple(jt.core._get_float32_precision())
        # A real native factory observes the selected frontend even when no
        # ContextVar entry has ever existed. Meta-only: no CUDA work/math.
        try:
            factory_type = type(jt.core.meta_empty((1,), 'float32'))
        finally:
            jt.core._reset_float32_precision(raw)
        return (raw,factory_type,int(jt.flags.amp_reg),
                {v.name:id(value) for v,value in contextvars.copy_context().items()
                 if v.name in ('jittor.tensor_frontend','jittor.tensor_placement')})
    # Inject at the newly selected real dW entry, rather than at the classic
    # handle which an all-strict backward no longer executes.
    monkeypatch.setattr(route, '_full_reduction_bf16_weight_adjoint',
                        SentinelOps().cublas_matmul)
    with jt.flag_scope(use_cuda=1,amp_reg=0):
        with _policy(jt,1):
            x,w = _tensors(jt,_values((32,128)),(True,True))
            with monkeypatch.context() as patch:
                patch.setattr(cls,'execute',execute)
                out = route.lt_linear_biasless_cuda(x,w)
            assert len(contexts) == 1
        with _policy(jt,0):
            loss = out.float32().sum()
            before = state()
            with pytest.raises(RuntimeError,match='BIASLESS_NATIVE_ADJOINT_SCOPE_SENTINEL'):
                jt.grad(loss,[x,w],retain_graph=True)
            assert state() == before


def test_biasless_contiguous_input_with_nonzero_storage_offset():
    jt,route,_ = _runtime()
    values = _values((32,128))
    fallback = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1,amp_reg=0),_policy(jt,1):
        backing = jt.array(np.concatenate((np.zeros((1,128),np.float32),values[0]),axis=0)).bfloat16().to_device(0)
        backing.sync()
        x = backing[1:]
        x.stop_grad()
        weight = _tensors(jt,(values[1],),(False,))[0]
        assert x._storage_is_contiguous() and x._storage_offset() == 128
        assert route._supports_full_reduction_bf16_biasless(x,weight)
        actual = route.lt_linear_biasless_cuda(x,weight)
        dense = jt.array(values[0]).bfloat16().to_device(0).stop_grad()
        expected = route.lt_linear_biasless_cuda(dense,weight)
        assert actual is not None and expected is not None
        np.testing.assert_array_equal(_host(actual),_host(expected))
        reference = _bf16(values[0].astype(np.float64)@values[1].astype(np.float64).T)
        np.testing.assert_allclose(_host(actual),reference,rtol=.016,atol=1e-5)
        assert x._storage_is_contiguous() and x._storage_offset() == 128
        np.testing.assert_array_equal(_host(x),values[0])
    assert jt.core.backend_fallback_count() == fallback
