"""CUDA cross-entropy keeps FP32 opmath through forward and delayed backward."""
from contextlib import nullcontext
import numpy as np
import pytest
import torch
import jittor as jt
from _helpers import capability

pytestmark = pytest.mark.cuda

@pytest.fixture(autouse=True)
def cuda_only():
    if not capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime required')
    before = jt.core.backend_fallback_count()
    yield
    assert jt.core.backend_fallback_count() == before


def host(x):
    x.sync()
    assert x.location() == 'device'
    return x.detach().float().cpu().numpy().copy()


@pytest.mark.parametrize('dtype', (torch.float16, torch.bfloat16, torch.float32))
@pytest.mark.parametrize('case', ('index', 'weighted_smooth', 'soft'))
@pytest.mark.parametrize('reduction', ('none', 'sum', 'mean'))
def test_function_and_class_match_explicit_fp32(dtype, case, reduction):
    values = np.linspace(-3, 4, 35, dtype=np.float32).reshape(5, 7)
    weight = torch.tensor(np.linspace(.5, 1.5, 7, dtype=np.float32), device='cuda:0') if case != 'index' else None
    if case == 'soft':
        target = torch.softmax(torch.tensor(values[::-1].copy(), device='cuda:0'), dim=-1).to(dtype)
    else:
        target = torch.tensor([0, 3, -100, 6, 1], device='cuda:0', dtype=torch.int64)
    kw = dict(weight=weight, reduction=reduction, label_smoothing=.1 if case == 'weighted_smooth' else 0.)
    criterion = torch.nn.CrossEntropyLoss(**kw).cuda()
    records = []
    for call, enabled in ((torch.nn.functional.cross_entropy, False), (torch.nn.functional.cross_entropy, True), (criterion, True)):
        x = torch.tensor(values, device='cuda:0', dtype=dtype, requires_grad=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=enabled):
            y = call(x if enabled else x.float(), target if enabled or case != 'soft' else target.float(), **kw) if call is torch.nn.functional.cross_entropy else call(x, target)
        assert y.dtype == torch.float32
        g, = torch.autograd.grad(y.sum(), x)
        assert g.dtype == dtype
        records.append((host(y), host(g)))
    for actual in records[1:]:
        for a, b in zip(actual, records[0]):
            np.testing.assert_array_equal(a, b)
    if weight is not None:
        assert 'weight' in criterion.state_dict()


@pytest.mark.parametrize('dtype', (torch.float16, torch.bfloat16, torch.float32))
@pytest.mark.parametrize('backward_inside', (False, True))
def test_logits_gradient_and_hvp_with_delayed_backward(backward_inside, dtype):
    values = np.linspace(-2, 2, 21, dtype=np.float32).reshape(3, 7)
    direction = np.cos(values).astype(np.float32)
    x = torch.tensor(values, device='cuda:0', dtype=dtype, requires_grad=True)
    rounded = host(x)
    target = torch.tensor([1, 4, 0], device='cuda:0', dtype=torch.int64)
    v = torch.tensor(direction, device='cuda:0')
    rounded_direction = host(v.to(dtype))
    saved_amp = int(jt.flags.amp_reg)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = torch.nn.functional.cross_entropy(x, target, reduction='sum')
        if backward_inside:
            g, = torch.autograd.grad(y, x, create_graph=True)
    if not backward_inside:
        g, = torch.autograd.grad(y, x, create_graph=True)
    h, = torch.autograd.grad((g * v).sum(), x)
    p = np.exp(rounded - rounded.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
    expected_g = p.copy(); expected_g[np.arange(3), [1, 4, 0]] -= 1
    expected_h = p * (rounded_direction - (p * rounded_direction).sum(axis=1, keepdims=True))
    rtol = .016 if dtype == torch.bfloat16 else (.001 if dtype == torch.float16 else 1.3e-6)
    assert g.dtype == h.dtype == dtype
    np.testing.assert_allclose(host(g), expected_g, rtol=rtol, atol=1e-5)
    np.testing.assert_allclose(host(h), expected_h, rtol=rtol, atol=1e-5)
    assert int(jt.flags.amp_reg) == saved_amp


def test_double_input_is_not_downcast_and_autocast_state_restores_on_error():
    x = torch.tensor([[1., 2., 3.]], device='cuda:0', dtype=torch.float64)
    target = torch.tensor([2], device='cuda:0', dtype=torch.int64)
    saved = int(jt.flags.amp_reg)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        outer = int(jt.flags.amp_reg)
        assert torch.nn.functional.cross_entropy(x, target).dtype == torch.float64
        with pytest.raises((ValueError, RuntimeError, AssertionError)):
            torch.nn.functional.cross_entropy(x, target, reduction='invalid')
        assert torch.is_autocast_enabled('cuda') and int(jt.flags.amp_reg) == outer
    assert int(jt.flags.amp_reg) == saved


@pytest.mark.parametrize('dtype', (torch.float16, torch.bfloat16))
def test_native_ce_narrow_input_retains_second_derivative(dtype):
    # Exercise Rows' own narrow-input cast, rather than the Torch autocast cast.
    values = np.linspace(-1, 1, 21, dtype=np.float32).reshape(3, 7)
    x = torch.tensor(values, device='cuda:0', dtype=dtype, requires_grad=True)
    rounded = host(x)
    target = torch.tensor([1, 4, 0], device='cuda:0', dtype=torch.int64)
    direction = np.sin(values).astype(np.float32)
    v = torch.tensor(direction, device='cuda:0')
    rounded_direction = host(v.to(dtype))
    loss = jt.nn.cross_entropy_loss(x, target, reduction='sum')
    g, = torch.autograd.grad(loss, x, create_graph=True)
    h, = torch.autograd.grad((g.float() * v).sum(), x)
    p = np.exp(rounded - rounded.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
    expected_h = p * (rounded_direction - (p * rounded_direction).sum(axis=1, keepdims=True))
    assert g.dtype == h.dtype == dtype
    np.testing.assert_allclose(host(h), expected_h, rtol=.016 if dtype == torch.bfloat16 else .001, atol=1e-5)


@pytest.mark.parametrize("autocast_enabled", [False, True])
def test_large_cuda_ce_partition_keeps_analytic_hvp(autocast_enabled):
    # The large-row normalization path must preserve its differentiable
    # original input, including when backward happens after autocast exits.
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    classes = 32768
    rng = np.random.RandomState(319)
    raw = rng.normal(0., .4, (2, classes)).astype(np.float32)
    direction = np.linspace(-1000., 1000., classes, dtype=np.float32)[None, :]
    direction = np.repeat(direction, 2, axis=0)
    labels = np.array([17, classes - 3], dtype=np.int64)
    cotangent = np.array([1.25, -.75], dtype=np.float32)
    x = torch.tensor(raw, dtype=torch.float32, device="cuda", requires_grad=True)
    target = torch.tensor(labels, dtype=torch.int64, device="cuda")
    with torch.autocast("cuda", enabled=autocast_enabled, dtype=torch.bfloat16):
        loss = torch.nn.functional.cross_entropy(x, target, reduction="none")
    seed = torch.tensor(cotangent, dtype=torch.float32, device="cuda")
    g, = torch.autograd.grad(loss, x, grad_outputs=seed, create_graph=True)
    v = torch.tensor(direction, dtype=torch.float32, device="cuda")
    hvp, = torch.autograd.grad(g, x, grad_outputs=v)
    wide = raw.astype(np.float64)
    exponential = np.exp(wide - wide.max(axis=1, keepdims=True))
    probability = exponential / exponential.sum(axis=1, keepdims=True)
    reference_gradient = probability.copy()
    reference_gradient[np.arange(2), labels] -= 1.
    reference_gradient *= cotangent[:, None]
    reference_hvp = (probability * (direction - (probability * direction).sum(axis=1, keepdims=True))
                     * cotangent[:, None])
    assert g.dtype == hvp.dtype == torch.float32
    assert str(g.device) == str(hvp.device) == "cuda:0"
    actual_gradient = g.detach().cpu().numpy()
    actual_hvp = hvp.detach().cpu().numpy()
    assert np.isfinite(actual_hvp).all() and np.count_nonzero(actual_hvp) > classes
    np.testing.assert_allclose(actual_gradient, reference_gradient, rtol=1.3e-6, atol=1e-5)
    np.testing.assert_allclose(actual_hvp, reference_hvp, rtol=1.3e-6, atol=1e-5)


@pytest.mark.parametrize("autocast_enabled", [False, True])
def test_cuda_ce_target_fma_keeps_mixed_second_derivatives(autocast_enabled):
    # libm fmaf is an independent one-rounding oracle; the separately rounded
    # target expression must disagree for at least one cancellation case.
    import ctypes
    import ctypes.util
    from jittor.backends.cuda.kernels.nn.cross_entropy_cuda import combine_gradient
    libm = ctypes.CDLL(ctypes.util.find_library("m"))
    fused = libm.fmaf
    fused.argtypes = [ctypes.c_float] * 3
    fused.restype = ctypes.c_float
    raw = np.array([[.25, .999653, .125, .75],
                    [.5, .125, .99999994, .875]], dtype=np.float32)
    scales = np.array([1./119., -1./119.], dtype=np.float32)
    targets = np.array([1, 2], dtype=np.int64)
    expected = raw * scales[:, None]
    separate = expected.copy()
    for row, col in enumerate(targets):
        expected[row, col] = fused(float(raw[row, col]), float(scales[row]), -float(scales[row]))
        separate[row, col] -= scales[row]
    assert np.any(expected != separate)
    p = torch.tensor(raw, device="cuda", requires_grad=True)
    s = torch.tensor(scales, device="cuda", requires_grad=True)
    t = torch.tensor(targets, device="cuda", dtype=torch.int64)
    seed = np.linspace(-.7, .9, raw.size, dtype=np.float32).reshape(raw.shape)
    vp = np.linspace(.3, 1.2, raw.size, dtype=np.float32).reshape(raw.shape)
    vs = np.array([.4, -.6], dtype=np.float32)
    u = torch.tensor(seed, device="cuda")
    with torch.autocast("cuda", enabled=autocast_enabled, dtype=torch.bfloat16):
        y = combine_gradient(p, s, t)
    np.testing.assert_array_equal(host(y), expected)
    gp, gs = torch.autograd.grad((y*u).sum(), (p, s), create_graph=True)
    value = (gp*torch.tensor(vp, device="cuda")).sum() + (gs*torch.tensor(vs, device="cuda")).sum()
    hp, hs = torch.autograd.grad(value, (p, s))
    onehot = np.zeros_like(raw); onehot[np.arange(2), targets] = 1.
    for actual, reference in ((gp, seed*scales[:, None]),
                              (gs, (seed.astype(np.float64)*(raw-onehot)).sum(axis=1)),
                              (hp, seed*vs[:, None]),
                              (hs, (seed.astype(np.float64)*vp).sum(axis=1))):
        assert actual.dtype == torch.float32
        np.testing.assert_allclose(host(actual), reference, rtol=1.3e-6, atol=1e-5)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("reduction", ("none", "sum", "mean"))
def test_low_log_composite_cuda(monkeypatch, dtype, reduction):
    monkeypatch.setenv("JITTOR_TORCH_CE_LOW_LOG", "1")
    values = np.linspace(-3, 4, 35, dtype=np.float32).reshape(5, 7)
    target = torch.tensor([0, 3, -100, 6, 1], device="cuda", dtype=torch.int64)
    records = []
    for mode in ("explicit", "function", "class"):
        x = torch.tensor(values, device="cuda", dtype=dtype, requires_grad=True)
        if mode == "explicit":
            logp = torch.nn.functional.log_softmax(x, dim=-1).to(dtype).float()
            rows = torch.tensor([0, 1, 3, 4], device="cuda", dtype=torch.int64)
            y = torch.nn.functional.nll_loss(logp[rows], target[rows], reduction=reduction)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if mode == "class":
                    y = torch.nn.CrossEntropyLoss(reduction=reduction)(x, target)
                else:
                    y = torch.nn.functional.cross_entropy(x, target, reduction=reduction)
        grad, = torch.autograd.grad(y.sum(), x)
        assert y.dtype == torch.float32 and grad.dtype == dtype
        result = host(y)
        if reduction == "none" and mode != "explicit":
            assert result[2] == 0
            result = np.delete(result, 2)
        records.append((result, host(grad)))
    for actual in records[1:]:
        for got, expected in zip(actual, records[0]):
            np.testing.assert_array_equal(got, expected)
