"""Scoped classic cuBLAS selection for dense BF16 biasless Linear."""
import importlib

import jittor as jt
import numpy as np
import pytest
import torch

from jittor.compat.torch.frontend import (
    capture_conv_benchmark_policy,
    conv_benchmark_replay_policy,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture
def policy():
    cuda = torch.backends.cuda
    old = cuda.preferred_blas_library()
    old_reduction = (cuda.matmul.allow_bf16_reduced_precision_reduction,
                     cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    count = jt.core.backend_fallback_count()
    try:
        cuda.matmul.allow_bf16_reduced_precision_reduction = False
        with jt.flag_scope(use_cuda=1):
            yield cuda
        assert jt.core.backend_fallback_count() == count
    finally:
        cuda.preferred_blas_library(old)
        cuda.matmul.allow_bf16_reduced_precision_reduction = old_reduction


def test_explicit_classic_linear_gradients(policy):
    policy.preferred_blas_library("cublas")
    rng = np.random.default_rng(23)
    x, w, g = [rng.integers(-1, 2, size=s).astype(np.float32) / 8
               for s in ((2, 32, 128), (128, 128), (2, 32, 128))]
    def cuda(a):
        return torch.tensor(a, device="cuda", dtype=torch.bfloat16)
    a = cuda(x).requires_grad_(True)
    b = cuda(w).requires_grad_(True)
    out = torch.nn.functional.linear(a, b)
    policy.preferred_blas_library("default")
    out.backward(cuda(g))
    for value, expected in [(out, x @ w.T), (a.grad, g @ w),
                            (b.grad, g.reshape(-1, 128).T @ x.reshape(-1, 128))]:
        assert value.is_cuda and value.dtype == torch.bfloat16
        np.testing.assert_array_equal(value.detach().float().cpu().numpy(), expected)


def test_explicit_classic_scope(policy, monkeypatch):
    route = importlib.import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
    old = route._lt_linear_biasless_forward
    seen = []

    def observe(x, w):
        seen.append(1)
        return old(x, w)

    monkeypatch.setattr(route, "_lt_linear_biasless_forward", observe)
    a = torch.ones((64, 128), device="cuda", dtype=torch.bfloat16)
    layer = torch.nn.Linear(128, 128, bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        policy.preferred_blas_library("default")
        layer(a)
        assert len(seen) == 1
        policy.preferred_blas_library("cublas")
        snapshot = capture_conv_benchmark_policy(jt)
        layer(a)
        assert len(seen) == 1
        policy.preferred_blas_library("cublaslt")
        with conv_benchmark_replay_policy(snapshot, jt):
            layer(a)
        assert len(seen) == 1
        layer(a)
        assert len(seen) == 2
        policy.matmul.allow_bf16_reduced_precision_reduction = (False, False)
        policy.preferred_blas_library("cublas")
        assert route.lt_linear_biasless_cuda(a, layer.weight) is None


def test_frozen_sliced_sequence(policy, monkeypatch):
    policy.preferred_blas_library("cublas")
    seen = []
    original = jt.nn.bmm_transpose

    def observe(a, b):
        seen.append(tuple(a.shape))
        return original(a, b)

    monkeypatch.setattr(jt.nn, "bmm_transpose", observe)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    source = torch.ones((3, 11, 16), **opts).requires_grad_(True)
    weight = torch.ones((32, 16), **opts)
    x = source[:, 4:, :]
    assert x.stride() == (176, 16, 1)
    y = torch.nn.functional.linear(x, weight)
    assert seen == [(3, 7, 16)]
    assert y.is_cuda and y.dtype == torch.bfloat16
    np.testing.assert_array_equal(y.detach().float().cpu().numpy(), 16)
    y.backward(torch.ones_like(y))
    assert source.grad.is_cuda and weight.grad is None
    dx = source.grad.float().cpu().numpy()
    np.testing.assert_array_equal(dx[:, :4], 0)
    np.testing.assert_array_equal(dx[:, 4:], 32)
    assert x.stride() == (176, 16, 1)
    torch.nn.functional.linear(x.contiguous(), weight)
    torch.nn.functional.linear(x, weight.clone().requires_grad_(True))
    assert seen == [(3, 7, 16)]


@pytest.mark.parametrize("preference", ["default", "cublas"])
def test_weight_gradient_captures_backend_and_keeps_mixed_derivatives(policy, monkeypatch, preference):
    route = importlib.import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
    calls = []
    classic = route._classic_weight_adjoint_forward

    def observe(g, x):
        calls.append((tuple(g.shape), tuple(x.shape)))
        return classic(g, x)

    monkeypatch.setattr(route, "_classic_weight_adjoint_forward", observe)
    policy.preferred_blas_library(preference)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x, w, g = [torch.ones(shape, **opts).requires_grad_(True)
               for shape in ((2, 32, 128), (128, 128), (2, 32, 128))]
    loss = (torch.nn.functional.linear(x, w).float() * g.float()).sum()
    policy.preferred_blas_library("default" if preference == "cublas" else "cublas")
    dw = torch.autograd.grad(loss, w, create_graph=True)[0]
    assert calls == ([((64, 128), (64, 128))] if preference == "cublas" else [])
    dx, dg = torch.autograd.grad(dw.float().sum(), (x, g))
    for tensor, expected in ((dw, 64), (dx, 128), (dg, 128)):
        assert tensor.is_cuda and tensor.dtype == torch.bfloat16
        np.testing.assert_array_equal(tensor.detach().float().cpu().numpy(), expected)


@pytest.mark.parametrize("preference", ["default", "cublas"])
def test_biased_weight_gradient_captures_backend_and_keeps_mixed_derivatives(policy, monkeypatch, preference):
    route = importlib.import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
    calls = []
    classic = route._classic_weight_adjoint_forward

    def observe(g, x):
        calls.append((tuple(g.shape), tuple(x.shape)))
        return classic(g, x)

    monkeypatch.setattr(route, "_classic_weight_adjoint_forward", observe)
    policy.preferred_blas_library(preference)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x, w, g = [torch.ones(shape, **opts).requires_grad_(True)
               for shape in ((2, 32, 128), (128, 128), (2, 32, 128))]
    bias = torch.ones((128,), **opts).requires_grad_(True)
    loss = (torch.nn.functional.linear(x, w, bias).float() * g.float()).sum()
    policy.preferred_blas_library("default" if preference == "cublas" else "cublas")
    dw, db, gx = torch.autograd.grad(loss, (w, bias, x), create_graph=True)
    assert calls == ([((64, 128), (64, 128))] if preference == "cublas" else [])
    dx, dg = torch.autograd.grad(dw.float().sum(), (x, g))
    for tensor, expected in ((db, 64), (gx, 128), (dw, 64), (dx, 128), (dg, 128)):
        assert tensor.is_cuda and tensor.dtype == torch.bfloat16
        np.testing.assert_array_equal(tensor.detach().float().cpu().numpy(), expected)
