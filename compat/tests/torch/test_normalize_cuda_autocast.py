"""CUDA autocast normalize keeps separate norm and division adjoints."""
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


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_normalize_amp_adjoint(dtype):
    values = np.array([[0., 0.], [3., 4.]], dtype=np.float32)
    x = torch.tensor(values, dtype=dtype, device='cuda', requires_grad=True)
    with torch.autocast('cuda', dtype=dtype):
        y = torch.nn.functional.normalize(x, dim=-1, eps=.125)
    assert y.dtype == torch.float32
    g, = torch.autograd.grad(y.sum(), x)
    assert g.dtype == dtype
    v = host(x)
    n = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), .125)
    np.testing.assert_allclose(host(y), v / n, rtol=2e-6, atol=1e-7)
    # At [3, 4], d(sum(y))/dx = 1/5 - 7*x/125. Each contribution
    # crosses the low-precision boundary before their final addition.
    direct = torch.tensor([.2, .2], device='cuda', dtype=dtype)
    via_norm = torch.tensor([-.168, -.224], device='cuda', dtype=dtype)
    np.testing.assert_array_equal(host(g)[0], [8., 8.])
    np.testing.assert_array_equal(host(g)[1], host(direct + via_norm))


def test_normalize_outside_autocast():
    x = torch.tensor([[3., 4.]], device='cuda', dtype=torch.bfloat16)
    y = torch.nn.functional.normalize(x)
    assert y.dtype == x.dtype
    np.testing.assert_allclose(host(y), [[.6, .8]], rtol=.005)


def test_bfloat16_vectorized_row():
    values = np.random.default_rng(13).standard_normal((4, 1024)).astype('f')
    values[0] = 0
    x = torch.tensor(values, dtype=torch.bfloat16, device='cuda', requires_grad=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = torch.nn.functional.normalize(x, dim=1, eps=.125)
    v = host(x)
    lanes = (v * v).reshape(4, 256, 4)
    sums = np.add.accumulate(lanes, axis=-1)[:, :, -1]
    while sums.shape[1] > 1:
        left, right = np.split(sums, 2, axis=1)
        sums = left + right
    np.testing.assert_array_equal(host(y), v / np.maximum(np.sqrt(sums), .125))
    g, = torch.autograd.grad(y.sum(), x)
    assert g.dtype == x.dtype
    np.testing.assert_array_equal(host(g)[0], np.full(1024, 8.))


@pytest.mark.parametrize("rows, width", [(2, 256), (4, 128), (8, 64), (15, 64), (16, 32)])
def test_bfloat16_block_height(rows, width):
    values = np.random.default_rng(1297).standard_normal((rows, 1024)).astype("f")
    x = torch.tensor(values, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = torch.nn.functional.normalize(x, dim=1)
    v = host(x)
    groups = (v * v).reshape(rows, -1, width, 4)
    lanes = np.add.accumulate(groups, axis=1)[:, -1]
    sums = np.add.accumulate(lanes, axis=2)[:, :, -1]
    while sums.shape[1] > 1:
        left, right = np.split(sums, 2, axis=1)
        sums = left + right
    np.testing.assert_array_equal(host(y), v / np.sqrt(sums))
    grad, = torch.autograd.grad(y.sum(), x)
    assert grad.is_cuda and grad.dtype == x.dtype and np.isfinite(host(grad)).all()
