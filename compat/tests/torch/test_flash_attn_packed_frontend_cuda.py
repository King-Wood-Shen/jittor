"""CUDA frontend boundaries only; fake producers do not validate Flash math.

The producer uses the real native CUDA factory under the adapter's scope, just
as a py::handle extension return uses the current frontend. Real packed kernel
layout/numerics and VJPs require the independent official-source CUDA gates.
"""
from contextlib import contextmanager
from types import ModuleType

import jittor as jt
import numpy as np
import pytest
import torch

from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.compat.shim.backends import flash_attention as facade
from jittor.compat.torch.frontend import tensor_frontend


ENTRIES = (
    ('flash_attn_func', 'fwd'),
    ('flash_attn_qkvpacked_func', 'qkvpacked_fwd'),
    ('flash_attn_kvpacked_func', 'kvpacked_fwd'),
    ('flash_attn_varlen_func', 'varlen_fwd'),
    ('flash_attn_varlen_qkvpacked_func', 'varlen_qkvpacked_fwd'),
    ('flash_attn_varlen_kvpacked_func', 'varlen_kvpacked_fwd'),
)


def require_cuda():
    if not torch.cuda.is_available():
        pytest.skip('Packed frontend contracts require actual CUDA')
    assert bool(jt.flags.use_cuda)


@contextmanager
def native_ambient():
    # Native input in a native ambient scope stays native. An explicitly
    # selected outer Torch scope remains authoritative in the separate test.
    previous = jt.core._set_tensor_frontend_type(jt.Var)
    try:
        yield
    finally:
        jt.core._reset_tensor_frontend_type(previous)


def inputs(entry, frontend):
    def make(shape):
        if frontend == 'torch':
            return torch.zeros(shape, device='cuda', dtype=torch.bfloat16)
        value = jt.zeros(shape, dtype='bfloat16')
        assert type(value) is jt.Var
        return value

    def cu():
        if frontend == 'torch':
            return torch.tensor([0, 3], dtype=torch.int32, device='cuda')
        value = jt.array(np.asarray([0, 3], dtype=np.int32))
        assert type(value) is jt.Var
        return value

    if entry == 'fwd':
        args = (make((1, 3, 2, 64)), make((1, 3, 1, 64)), make((1, 3, 1, 64)))
    elif entry == 'qkvpacked_fwd':
        args = (make((1, 3, 3, 2, 64)),)
    elif entry == 'kvpacked_fwd':
        args = (make((1, 3, 2, 64)), make((1, 3, 2, 1, 64)))
    elif entry == 'varlen_fwd':
        args = (make((3, 2, 64)), make((3, 1, 64)), make((3, 1, 64)), cu(), cu(), 3, 3)
    elif entry == 'varlen_qkvpacked_fwd':
        args = (make((3, 3, 2, 64)), cu(), 3)
    else:
        assert entry == 'varlen_kvpacked_fwd'
        args = (make((3, 2, 64)), make((3, 2, 1, 64)), cu(), cu(), 3, 3)
    return args


def output_shape(entry, first):
    shape = tuple(first.shape)
    if entry == 'qkvpacked_fwd':
        return shape[:2] + shape[3:]
    if entry == 'varlen_qkvpacked_fwd':
        return shape[:1] + shape[2:]
    return shape


def backend(tmp_path, monkeypatch, *, fail=False):
    calls = []
    low = ModuleType('unreachable_dense_backend')

    def forbidden(*args, **kwargs):
        raise AssertionError('The packed frontend test entered the dense/split route')

    for name in ('fwd', 'varlen_fwd', 'bwd', 'varlen_bwd'):
        setattr(low, name, forbidden)
    packed = ModuleType('frontend_only_cuda_producer')

    def producer(name):
        def produce(*args):
            value = jt.zeros(output_shape(name, args[0]), dtype='bfloat16')
            value.sync()
            # This is real device execution, but deliberately not Flash math.
            assert value.location() == 'device'
            assert tuple(value.dlpack_device()) == (2, 0)
            calls.append((name, value))
            if fail:
                raise RuntimeError('packed frontend sentinel')
            return value
        return produce

    for _, name in ENTRIES:
        setattr(packed, name, producer(name))
    # No external Flash source or build is needed for this boundary test.
    monkeypatch.setattr(facade, '_official_head_dims', lambda root: ['64'])
    monkeypatch.setattr(facade, '_official_dtypes', lambda: ['bf16'])
    return facade._make_official_backend(low, tmp_path, packed), calls


def state():
    return (jt.core._get_autograd_policy(), jt.core._get_float32_precision())


def assert_native_restored(before):
    assert state() == before
    assert type(jt.zeros((1,), dtype='bfloat16')) is jt.Var


@pytest.mark.parametrize('public,entry', ENTRIES)
@pytest.mark.parametrize('frontend', ['torch', 'native'])
def test_all_packed_entries_preserve_frontend_and_cuda(public, entry, frontend, tmp_path, monkeypatch):
    require_cuda()
    with native_ambient(), jt.no_grad(), forbid_backend_fallbacks():
        module, calls = backend(tmp_path, monkeypatch)
        args = inputs(entry, frontend)
        before = state()
        initial = int(jt.core.backend_fallback_count())
        result = getattr(module, public)(*args)
        assert len(calls) == 1 and calls[0][0] == entry
        assert result is calls[0][1]
        assert tuple(result.shape) == output_shape(entry, args[0])
        if frontend == 'torch':
            assert type(result) is torch.Tensor
            assert result.dtype == torch.bfloat16 and str(result.device) == 'cuda:0'
        else:
            assert type(result) is jt.Var and not isinstance(result, torch.Tensor)
            assert str(result.dtype) == 'bfloat16'
        assert result.location() == 'device'
        assert tuple(result.dlpack_device()) == (2, 0)
        assert int(jt.core.backend_fallback_count()) == initial
        assert_native_restored(before)


@pytest.mark.parametrize('public,entry', ENTRIES)
@pytest.mark.parametrize('frontend', ['torch', 'native'])
def test_packed_exception_restores_frontend_precision_and_policy(public, entry, frontend, tmp_path, monkeypatch):
    require_cuda()
    with native_ambient(), jt.no_grad(), forbid_backend_fallbacks():
        module, calls = backend(tmp_path, monkeypatch, fail=True)
        args = inputs(entry, frontend)
        before = state()
        initial = int(jt.core.backend_fallback_count())
        with pytest.raises(RuntimeError, match='packed frontend sentinel'):
            getattr(module, public)(*args)
        assert len(calls) == 1 and calls[0][0] == entry
        assert type(calls[0][1]) is (torch.Tensor if frontend == 'torch' else jt.Var)
        assert int(jt.core.backend_fallback_count()) == initial
        assert_native_restored(before)


def test_native_input_respects_explicit_outer_torch_scope(tmp_path, monkeypatch):
    require_cuda()
    with native_ambient(), jt.no_grad(), forbid_backend_fallbacks():
        module, calls = backend(tmp_path, monkeypatch)
        args = inputs('fwd', 'native')
        before = state()
        # Native inputs do not override an explicit outer frontend. This is
        # the existing tensor_frontend/enter_tensor_frontend convention.
        with tensor_frontend(torch.Tensor, device='cuda'):
            inside = state()
            result = module.flash_attn_func(*args)
            assert type(result) is torch.Tensor and result.dtype == torch.bfloat16
            assert state() == inside
            assert type(jt.zeros((1,), dtype='bfloat16')) is torch.Tensor
        assert len(calls) == 1
        assert_native_restored(before)


def test_varlen_qkv_unbound_views(tmp_path, monkeypatch):
    require_cuda()
    with torch.no_grad(), forbid_backend_fallbacks():
        module, _ = backend(tmp_path, monkeypatch)
        values = torch.arange(5 * 3 * 2 * 64, device="cuda").reshape(5, 3, 2, 64).bfloat16()
        expected = values.float().cpu().numpy().copy()
        views = values.permute(1, 0, 2, 3).unbind(0)
        cu = torch.tensor([0, 5], dtype=torch.int32, device="cuda")

        def check_layout(q, k, v, *args):
            for i, value in enumerate((q, k, v)):
                assert value.is_contiguous()
                np.testing.assert_array_equal(value.float().cpu().numpy(), expected[:, i])
            return q

        monkeypatch.setattr(module._flashattn_jittor_packed_low_level, "varlen_fwd", check_layout)
        result = module.flash_attn_varlen_func(*views, cu, cu, 5, 5)
        assert result.is_contiguous()
