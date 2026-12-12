"""BF16 autocast Linear with independently typed operand storage.

Exact dyadic inputs permit an independent integer-grid GEMM reference.  A
returned FP32 gradient still represents BF16 GEMM opmath cast back to storage;
its dtype must be FP32, without claiming that the GEMM was evaluated in FP32.
"""
from contextlib import nullcontext
import itertools
import sys
import numpy as np
import pytest
import torch
import jittor as jt
from _helpers import capability
from _helpers.precision_reference import round_bfloat16 as _bf16
from _helpers.bf16_linear_reference import _explicit_bf16_hvp
from jittor.compat.torch.frontend import tensor_frontend
from jittor._runtime.fallback import forbid_backend_fallbacks

pytestmark = pytest.mark.cuda
_STORAGE = tuple(itertools.product((torch.float32, torch.bfloat16), repeat=2))
_MASKS = tuple(itertools.product((False, True), repeat=2))


@pytest.fixture(autouse=True)
def _strict_cuda():
    if not capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('real CUDA runtime required')
    assert hasattr(torch, '_torch_compat_install_context')
    policy = torch.backends.cuda.matmul
    previous = (policy.allow_bf16_reduced_precision_reduction,
                policy.allow_bf16_reduced_precision_reduction_split_k)
    precision = torch.get_float32_matmul_precision()
    fallback = jt.core.backend_fallback_count()
    try:
        torch.set_float32_matmul_precision('highest')
        policy.allow_bf16_reduced_precision_reduction = False
        with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
            yield
            jt.sync_all(True)
        assert jt.core.backend_fallback_count() == fallback
    finally:
        policy.allow_bf16_reduced_precision_reduction = previous
        torch.set_float32_matmul_precision(precision)


def _route():
    public = torch.nn.functional.linear
    owner = sys.modules[public.__module__]
    context = owner.get_install_context(owner.jt)
    entry = context.state['nn_functional_native']['_jt_linear'].__globals__['_lt_linear_cuda']
    return sys.modules[entry.__module__]


def _state():
    precision = tuple(jt.core._get_float32_precision())
    try:
        factory = type(jt.core.meta_empty((1,), 'float32'))
    finally:
        jt.core._reset_float32_precision(precision)
    return (precision, factory, int(jt.flags.amp_reg),
            torch.get_float32_matmul_precision(), str(torch.get_default_dtype()),
            str(torch.get_default_device()), torch.is_grad_enabled(),
            torch.is_autocast_enabled('cuda'))


def _host(value, dtype):
    assert value.dtype == dtype and str(value.device) == 'cuda:0'
    value.sync()
    assert value.location() == 'device'
    return value.detach().float().cpu().numpy().copy()


def _fixture():
    rng = np.random.RandomState(255649)
    values = (rng.randint(-2, 3, (2, 3, 512)).astype(np.float32) / 32,
              rng.randint(-2, 3, (128, 512)).astype(np.float32) / 32)
    directions = tuple(rng.randint(-2, 3, value.shape).astype(np.float32) / 32
                       for value in values)
    return values, directions


def _operands(values, storage, mask, api):
    x, w = (torch.tensor(v, dtype=dtype, device='cuda:0', requires_grad=wants)
            for v, dtype, wants in zip(values, storage, mask))
    if api == 'module':
        class Nested(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = torch.nn.Linear(512, 128, bias=False,
                                                   device='cuda:0', dtype=storage[1])
                self.projection.weight = torch.nn.Parameter(w, requires_grad=mask[1])
                self.entries = []

            def forward(self, value):
                leaf = self.projection
                owner = type(leaf)._nn_frontend_owner
                scope = type(leaf)._dispatch_call.__globals__
                self.entries.append((int(owner.native_module._call_depth),
                                     id(leaf) in scope['_published_ids'],
                                     scope['_pipeline_state']['threshold']))
                assert all(not vars(leaf).get(key, {}) for key in
                           ('_forward_hooks', '_forward_pre_hooks',
                            '_input_backward_hooks', '_output_backward_hooks'))
                return leaf(value)
        module = Nested()
        w = module.projection.weight
        def invoke():
            result = module(x)
            depth, published, threshold = module.entries[-1]
            assert depth > 0 and threshold == 0
            if len(module.entries) > 1:
                assert published, 'Nested module must enter the actual published hot path'
            return result
    else:
        invoke = lambda: torch.nn.functional.linear(x, w, None)
    return x, w, invoke


@pytest.mark.parametrize('storage', _STORAGE)
def test_autocast_storage_masks_cold_and_warm_without_hooks(storage):
    base, _ = _fixture()
    # FP32 storage deliberately contains values between adjacent BF16 values.
    # An omitted operand cast must not pass on an already-BF16 fixture.
    values = tuple(v + np.where(v != 0, np.float32(1. / 32768), np.float32(0))
                   if d == torch.float32 else v for v, d in zip(base, storage))
    rounded = tuple(_bf16(v) for v in values)
    for actual, original in zip(rounded, base):
        np.testing.assert_array_equal(actual, original)
    route = _route()
    expected_y = _bf16(rounded[0].astype(np.float64) @ rounded[1].astype(np.float64).T)
    rng = np.random.RandomState(257455)
    dy = rng.randint(-2, 3, expected_y.shape).astype(np.float32) / 16
    carrier = _bf16(dy).astype(np.float64)
    # The original native/classic dW expression: dY.T @ flattened X.
    expected = (_bf16(carrier @ rounded[1].astype(np.float64)),
                _bf16(carrier.reshape(-1, 128).T @ rounded[0].reshape(-1, 512).astype(np.float64)))
    for api in ('functional', 'module'):
        for index, mask in enumerate(_MASKS):
            x, w, invoke = _operands(values, storage, mask, api)
            # Same callable and operands, no hooks: the second call exercises
            # the actual hot dispatcher after the first graph was consumed.
            for repeat in range(2):
                with tensor_frontend(type(x), like=x, default_placement=False):
                    before = _state()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        assert int(jt.flags.amp_reg) == 64
                        assert route._supports_full_reduction_bf16_biasless(x, w)
                        y = invoke()
                    assert _state() == before
                np.testing.assert_array_equal(_host(y, torch.bfloat16), expected_y)
                assert y.requires_grad is any(mask)
                if any(mask):
                    dy_tensor = torch.tensor(dy, dtype=torch.float32, device='cuda:0')
                    loss = (y.float() * dy_tensor).sum()
                    inputs = tuple(value for value, needed in zip((x, w), mask) if needed)
                    # Exercise both backward ambient AMP values without a full
                    # cross product; switch on mask index and warm repetition.
                    amp_backward = bool((index + repeat) % 2)
                    with torch.autocast('cuda', dtype=torch.bfloat16) if amp_backward else nullcontext():
                        with tensor_frontend(type(x), like=x, default_placement=False):
                            state = _state()
                            grads = torch.autograd.grad(loss, inputs)
                            assert _state() == state
                    for actual, reference, dtype in zip(
                            grads, (v for v, m in zip(expected, mask) if m),
                            (d for d, m in zip(storage, mask) if m)):
                        np.testing.assert_allclose(_host(actual, dtype), reference, rtol=.016, atol=1e-5)
                assert x.grad is None and w.grad is None
        # Both leaves request gradients: no_grad is a separate hot-dispatch
        # contract from the frozen-mask case above, and must not build a tape.
        x, w, invoke = _operands(values, storage, (True, True), api)
        for repeat in range(2):
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                with tensor_frontend(type(x), like=x, default_placement=False):
                    state = _state()
                    assert route._supports_full_reduction_bf16_biasless(x, w)
                    result = invoke()
                    assert _state() == state
            assert not result.requires_grad
            np.testing.assert_array_equal(_host(result, torch.bfloat16), expected_y)
            assert x.grad is None and w.grad is None


@pytest.mark.parametrize('storage', _STORAGE)
def test_autocast_storage_nonzero_mixed_hvp_and_precision_restore(storage):
    values, directions = _fixture()
    expected = _explicit_bf16_hvp(values, directions, (True, True))
    x, w, invoke = _operands(values, storage, (True, True),
                             'module' if storage[1] == torch.float32 else 'functional')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = invoke()
        loss = y.float().square().sum()
    # Forward's explicit precision must survive a later public policy change.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    vectors = tuple(torch.tensor(v, dtype=d, device='cuda:0')
                    for v, d in zip(directions, storage))
    with tensor_frontend(type(x), like=x, default_placement=False):
        state = _state()
        first = torch.autograd.grad(loss, (x, w), create_graph=True)
        assert _state() == state
        second = torch.autograd.grad(sum((g * v).sum() for g, v in zip(first, vectors)), (x, w))
        assert _state() == state
    np.testing.assert_array_equal(_host(y, torch.bfloat16), expected['y'])
    for prefix, outputs in (('g', first), ('h', second)):
        for label, value, dtype in zip(('x', 'w'), outputs, storage):
            actual = _host(value, dtype)
            assert np.isfinite(actual).all() and np.count_nonzero(actual)
            np.testing.assert_allclose(actual, expected[prefix + label], rtol=.016, atol=1e-5,
                                       err_msg=prefix + label + ' independent rounded oracle')
    assert x.grad is None and w.grad is None


@pytest.mark.parametrize('case', ['fp32_amp0', 'fp16_amp', 'policy0', 'policy2',
                                   'cpu', 'strided_x', 'strided_w', 'fp16_storage',
                                   'fp64_storage', 'small'])
def test_storage_admission_does_not_expand_other_paths(case):
    route = _route()
    dtype = torch.float32
    device = 'cpu' if case == 'cpu' else 'cuda:0'
    shape_x, shape_w = (2, 3, 512), (128, 512)
    if case == 'small':
        shape_x, shape_w = (1, 8), (8, 8)
    if case == 'fp16_storage':
        dtype = torch.float16
    if case == 'fp64_storage':
        dtype = torch.float64
    if case == 'policy0':
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    if case == 'policy2':
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
    with jt.flag_scope(use_cuda=int(device != 'cpu')):
        if case == 'strided_x':
            x = torch.ones((2, 3, 1024), device=device, dtype=dtype)[..., ::2]
        else:
            x = torch.ones(shape_x, device=device, dtype=dtype)
        if case == 'strided_w':
            w = torch.ones((512, 128), device=device, dtype=dtype).transpose(0, 1)
        else:
            w = torch.ones(shape_w, device=device, dtype=dtype)
        amp = (nullcontext() if case in ('fp32_amp0', 'cpu') else
               torch.autocast('cuda', dtype=torch.float16 if case == 'fp16_amp' else torch.bfloat16))
        with amp, tensor_frontend(type(x), like=x, default_placement=False):
            state = _state()
            # Public backend policy is installation state; native precision is
            # applied at the frontend boundary, not by a global flag setter.
            if case in ('policy0', 'policy2'):
                assert int(jt.core.bf16_reduction_state()) == (0 if case == 'policy0' else 2)
            assert not route._supports_full_reduction_bf16_biasless(x, w), case
            # None means public dispatch can continue to its original route.
            assert route.lt_linear_biasless_cuda(x, w) is None, case
            assert _state() == state
