"""Strict BF16 Linear adjoints against an independent, rounded HVP reference.

The bounded dyadic fixture has exactly representable FP32 accumulators;
every BF16 GEMM output and gradient sum is rounded explicitly.
"""
from contextlib import nullcontext
import numpy as np
import pytest
import torch
import jittor as jt
from _helpers import capability
from _helpers.bf16_linear_reference import _explicit_bf16_hvp
from _helpers.cuda_tensor_values import torch_bfloat16_cuda_values as _host_bf16
from jittor.compat.torch.frontend import tensor_frontend

pytestmark = pytest.mark.cuda






def _scope_state():
    raw = tuple(jt.core._get_float32_precision())
    try:
        factory = type(jt.core.meta_empty((1,), 'float32'))
    finally:
        jt.core._reset_float32_precision(raw)
    return dict(raw_precision=raw, factory_type=factory, amp=int(jt.flags.amp_reg),
                default_dtype=str(torch.get_default_dtype()), default_device=str(torch.get_default_device()),
                grad_enabled=bool(torch.is_grad_enabled()),
                requested_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                requested_split_k=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)



@pytest.mark.parametrize('mask', ((True, False), (False, True), (True, True)))
@pytest.mark.parametrize('autocast', (False, True))
def test_strict_input_adjoint_mixed_hvp_matches_explicit_bf16_reference(mask, autocast):
    if not capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime required')
    assert hasattr(torch, '_torch_compat_install_context')
    policy = torch.backends.cuda.matmul
    original_policy = (policy.allow_bf16_reduced_precision_reduction,
                       policy.allow_bf16_reduced_precision_reduction_split_k)
    original_precision = torch.get_float32_matmul_precision()
    fallback = jt.core.backend_fallback_count()
    try:
        torch.set_float32_matmul_precision('highest')
        policy.allow_bf16_reduced_precision_reduction = False
        rng = np.random.RandomState(255649)
        values = (rng.randint(-2, 3, (2, 3, 512)).astype(np.float32) / 32,
                  rng.randint(-2, 3, (128, 512)).astype(np.float32) / 32)
        directions = tuple(rng.randint(-2, 3, v.shape).astype(np.float32) / 32 for v in values)
        expected = _explicit_bf16_hvp(values, directions, mask)
        x, w = (torch.tensor(v, dtype=torch.bfloat16, device='cuda:0', requires_grad=needed)
                for v, needed in zip(values, mask))
        inputs = tuple(v for v, needed in zip((x, w), mask) if needed)
        vectors = tuple(torch.tensor(v, dtype=torch.bfloat16, device='cuda:0')
                        for v, needed in zip(directions, mask) if needed)
        with torch.autocast('cuda', dtype=torch.bfloat16) if autocast else nullcontext():
            y = torch.nn.functional.linear(x, w, None)
            loss = y.float().square().sum()
        policy.allow_bf16_reduced_precision_reduction = True
        with tensor_frontend(type(x), like=x, default_placement=False):
            state = _scope_state()
            assert state['factory_type'] is type(x)
            first = torch.autograd.grad(loss, inputs, create_graph=True)
            assert _scope_state() == state
            second = torch.autograd.grad(sum((g * v).sum() for g, v in zip(first, vectors)), inputs)
            assert _scope_state() == state
        assert policy.allow_bf16_reduced_precision_reduction is True and int(jt.flags.amp_reg) == 0
        np.testing.assert_array_equal(_host_bf16(y), expected['y'])
        labels = tuple(name for name, needed in zip(('x', 'w'), mask) if needed)
        for order, gradients in (('g', first), ('h', second)):
            for label, gradient in zip(labels, gradients):
                actual = _host_bf16(gradient)
                reference = expected[order + label]
                assert np.isfinite(actual).all() and np.count_nonzero(actual), order + label
                assert np.isfinite(reference).all() and np.count_nonzero(reference), order + label
                np.testing.assert_allclose(actual, reference, rtol=.016, atol=1e-5,
                                           err_msg=order + label + ' vs explicit BF16 reference')
        assert jt.core.backend_fallback_count() == fallback
    finally:
        policy.allow_bf16_reduced_precision_reduction = original_policy
        torch.set_float32_matmul_precision(original_precision)
