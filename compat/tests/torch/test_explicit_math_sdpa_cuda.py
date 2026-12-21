"""Explicit CUDA math attention and restoration of backend selection."""
import jittor as jt
import numpy as np
import pytest
import torch

from jittor.compat.torch.installers.nn.attention import _bf16_math_requested

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_bf16_math_attention():
    backend = torch.backends.cuda
    names = ("flash", "mem_efficient", "math", "cudnn")
    saved = {n: getattr(backend, n + "_sdp_enabled")() for n in names}
    initial = jt.core.backend_fallback_count()
    try:
        for n in names:
            getattr(backend, "enable_" + n + "_sdp")(n == "math")
        with jt.flag_scope(use_cuda=1):
            def values(rows):
                return torch.tensor([[rows]], dtype=torch.bfloat16, device="cuda",
                                    requires_grad=True)

            q = values([[1., 0.], [0., 1.]])
            k = values([[0., 1.], [1., 0.]])
            v = values([[1., 0.], [0., 1.]])
            mask = torch.tensor([[[[True, False], [False, False]]]],
                                device="cuda", dtype=torch.bool)
            assert _bf16_math_requested(q, k, v, mask, 0., None, False)
            assert not _bf16_math_requested(q, k, v, mask, .1, None, False)
            fn = torch.nn.functional.scaled_dot_product_attention
            out = fn(q, k, v, attn_mask=mask)
            assert out.is_cuda and out.dtype == torch.bfloat16
            np.testing.assert_array_equal(out.float().detach().cpu().numpy(),
                                          [[[[1., 0.], [0., 0.]]]])
            out.sum().backward()
            for t in (q, k):
                assert t.grad is not None and not t.grad.float().abs().max().item()
            np.testing.assert_array_equal(v.grad.float().cpu().numpy(),
                                          [[[[1., 1.], [0., 0.]]]])
            with torch.no_grad():
                inverse = fn(q, k, v, scale=-1.)
                assert abs(inverse[0, 0, 0, 0].item() - .7310586) < .005
            backend.enable_flash_sdp(True)
            assert not _bf16_math_requested(q, k, v, mask, 0., None, False)
    finally:
        for n, flag in saved.items():
            getattr(backend, "enable_" + n + "_sdp")(flag)
    assert jt.core.backend_fallback_count() == initial


def test_math_softmax_gradient_rounding_and_adjoint():
    from jittor._runtime.dispatch import try_dispatch
    with jt.flag_scope(use_cuda=1):
        p = np.full((2, 32), 1.0 / 32, dtype=np.float32)
        p[0, :2] = [0.027, 0.0355]
        g = np.linspace(-1, 2, 64, dtype=np.float32).reshape(2, 32)
        t = p * g
        row = t
        for width in (16, 8, 4, 2, 1):
            row = row[:, :width] + row[:, width:]
        expected = (t.astype(np.float64) - p.astype(np.float64) * row).astype(np.float32)
        x, y = [jt.array(a).start_grad() for a in (p, g)]
        result = try_dispatch("nn.math_softmax_backward", x, y)
        assert result is not None
        np.testing.assert_array_equal(result.numpy(), expected)
        dx, dy = jt.grad(result.sum(), [x, y])
        np.testing.assert_allclose(dx.numpy(), -np.broadcast_to(row, p.shape), atol=2e-6)
        np.testing.assert_allclose(dy.numpy(), np.zeros_like(g), atol=2e-6)


def test_bf16_math_grouped_causal_attention():
    backend = torch.backends.cuda
    names = ("flash", "mem_efficient", "math", "cudnn")
    saved = {n: getattr(backend, n + "_sdp_enabled")() for n in names}
    initial = jt.core.backend_fallback_count()
    try:
        for n in names:
            getattr(backend, "enable_" + n + "_sdp")(n == "math")
        with jt.flag_scope(use_cuda=1):
            def leaf(heads):
                return torch.tensor([heads], dtype=torch.bfloat16, device="cuda",
                                    requires_grad=True)

            def check(t, heads):
                assert t.is_cuda and t.dtype == torch.bfloat16
                np.testing.assert_array_equal(t.detach().float().cpu().numpy(), [heads])

            zeros = [[0., 0.], [0., 0.]]
            q = leaf([zeros] * 14)
            k = leaf([[[0., 0.], [1., 0.]]] * 2)
            v = leaf([[[0., 0.], [4., 0.]], [[0., 0.], [8., 0.]]])
            assert _bf16_math_requested(q, k, v, None, 0., 1., True)
            assert not _bf16_math_requested(q, k, v, None, 0., 1., False)
            assert not _bf16_math_requested(q[:, :3], k, v, None, 0., 1., True)
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True, scale=1.)
            # Each second token weights the two values equally.
            check(out, [[[0., 0.], [x, 0.]] for x in [2.] * 7 + [4.] * 7])
            out.sum().backward()
            check(q.grad, [[[0., 0.], [x, 0.]] for x in [1.] * 7 + [2.] * 7])
            check(k.grad, [zeros] * 2)
            check(v.grad, [[[10.5, 10.5], [3.5, 3.5]]] * 2)
    finally:
        for n, flag in saved.items():
            getattr(backend, "enable_" + n + "_sdp")(flag)
    assert jt.core.backend_fallback_count() == initial


def test_wide_math_inference():
    from jittor._runtime.dispatch import try_dispatch

    backend = torch.backends.cuda
    names = ("flash", "mem_efficient", "math", "cudnn")
    saved = {n: getattr(backend, n + "_sdp_enabled")() for n in names}
    initial = jt.core.backend_fallback_count()
    try:
        for name in names:
            getattr(backend, "enable_" + name + "_sdp")(name == "math")
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            for width in (1024, 1025, 2880, 4096, 4097):
                scores = np.full((3, width), -np.inf, np.float32)
                scores[0, [0, -1]] = 5.
                scores[2, :] = np.linspace(-15., 15., width)
                x = torch.tensor(scores, device="cuda", dtype=torch.float32)
                result = try_dispatch("nn.math_softmax_inference", x)
                if width in (1024, 4097):
                    assert result is None
                    continue
                assert result is not None and result.is_cuda
                values = result.float().cpu().numpy()
                expected = np.zeros_like(scores)
                expected[0, [0, -1]] = .5
                e = np.exp(scores[2].astype(np.float64) - 15.)
                expected[2] = e / e.sum()
                np.testing.assert_allclose(values, expected, rtol=2e-6, atol=1e-9)
            q = torch.zeros((1, 1, 2, 8), device="cuda", dtype=torch.bfloat16)
            k = torch.zeros((1, 1, 1025, 8), device="cuda", dtype=torch.bfloat16)
            mask = torch.tensor([[True] * 1025, [False] * 1025], device="cuda", dtype=torch.bool)
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, torch.ones_like(k), attn_mask=mask)
            assert out.is_cuda and out.dtype == torch.bfloat16
            np.testing.assert_array_equal(out.float().cpu().numpy(),
                                          [[[[1.] * 8, [0.] * 8]]])
    finally:
        for name, flag in saved.items():
            getattr(backend, "enable_" + name + "_sdp")(flag)
    assert jt.core.backend_fallback_count() == initial


def test_wide_math_softmax_reduction_order():
    """Lane 0 must retain contributions from the other warps in a wide row."""
    from jittor._runtime.dispatch import try_dispatch

    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        scores = np.full((1, 2880), -np.inf, dtype=np.float32)
        scores[0, 0] = 0
        scores[0, [256, 512, 768]] = -17
        x = torch.tensor(scores, device="cuda", dtype=torch.float32)
        p = try_dispatch("nn.math_softmax_inference", x)
        assert p is not None and p.is_cuda
        # exp(-17) is less than half an ulp at one. The first pair rounds to
        # one, while the second pair together rounds the total up by one ulp.
        expected = np.float32(1) / np.nextafter(np.float32(1), np.float32(2))
        assert p.cpu().numpy()[0, 0] == expected
    assert jt.core.backend_fallback_count() == initial


def test_short_math_rows_mask_and_gradient():
    from jittor._runtime.dispatch import try_dispatch
    with jt.flag_scope(use_cuda=1):
        before = jt.core.backend_fallback_count()
        data = np.linspace(-4, 3, 3 * 140, dtype=np.float32).reshape(3, 140)
        data[0] = -np.inf
        data[1, 35:] = -np.inf
        weights = np.linspace(0, 2, data.size, dtype=np.float32).reshape(data.shape)
        x = jt.array(data).start_grad()
        prob = try_dispatch("nn.math_softmax_rows", x)
        assert prob is not None
        dx = jt.grad((prob * jt.array(weights)).sum(), x)
        expected = np.exp(data.astype(np.float64))
        expected[1:] /= expected[1:].sum(axis=-1, keepdims=True)
        grad = expected * (weights - (expected * weights).sum(axis=-1, keepdims=True))
        for value, ref in [(prob, expected), (dx, grad)]:
            np.testing.assert_allclose(value.numpy(), ref, rtol=2e-5, atol=1e-7)
            np.testing.assert_array_equal(value.numpy()[0], 0)
        assert jt.core.backend_fallback_count() == before


@pytest.mark.parametrize("group", [5, 7, 8])
def test_math_head_repeat_adjoint(group):
    from jittor.compat.torch.installers.nn.attention import _math_expand_heads
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(72)
        x = torch.ones((1, 2, 32, 64), device="cuda", requires_grad=True)
        dy = rng.normal(size=(1, 2, group, 32, 64)).astype(np.float32)
        grad = torch.tensor(dy.reshape(1, 2 * group, 32, 64), device="cuda")
        y = _math_expand_heads(grad, x, "value")
        dx, = torch.autograd.grad(y, x, grad_outputs=grad)
        lanes = [dy[:, :, i].copy() for i in range(4)]
        for i in range(4, group):
            lanes[i % 4] += dy[:, :, i]
        assert dx.is_cuda
        np.testing.assert_array_equal(dx.detach().cpu().numpy(), sum(lanes))
