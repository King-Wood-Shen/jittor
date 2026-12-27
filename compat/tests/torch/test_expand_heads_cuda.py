"""Check BF16 repeated-head gradients, including order-sensitive cancellation."""
import jittor as jt
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("count", [5, 6, 7, 8])
def test_expand_heads_cuda(monkeypatch, count):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_HEAD_GRAD", "1")
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        x = torch.ones((2, 2, 1, 3, 16), device="cuda", dtype=torch.bfloat16,
                       requires_grad=True)
        y = x.expand(-1, -1, count, -1, -1)
        assert y.is_cuda and tuple(y.shape) == (2, 2, count, 3, 16)
        assert y.stride(2) == 0
        seed = np.zeros(y.shape, dtype=np.float32)
        seed[:, :, 0] = 2**25
        seed[:, :, 1] = 1
        seed[:, :, 4] = -(2**25)
        y.backward(torch.tensor(seed, device="cuda", dtype=torch.bfloat16))
        assert x.grad.is_cuda and x.grad.dtype == torch.bfloat16
        np.testing.assert_array_equal(x.grad.float().cpu().numpy(), np.ones(x.shape))
    assert jt.core.backend_fallback_count() == before


def test_expand_heads_autocast_cuda(monkeypatch):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_HEAD_GRAD", "1")
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        x = torch.ones((2, 2, 1, 3, 16), device="cuda", dtype=torch.bfloat16,
                       requires_grad=True)
        baseline = jt.flags.amp_reg
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = x.expand(-1, -1, 7, -1, -1)
            assert y.stride(2) == 0
        seed = np.zeros(y.shape, dtype=np.float32)
        # The first sample loses one in a lane, the second in the merge.
        seed[0, :, 0], seed[0, :, 4], seed[0, :, 1] = 256, 1, -256
        seed[1, :, 0], seed[1, :, 1], seed[1, :, 2] = 256, 1, -256
        y.backward(torch.tensor(seed, device="cuda", dtype=torch.bfloat16))
        assert jt.flags.amp_reg == baseline
        assert x.grad.is_cuda and x.grad.dtype == torch.bfloat16
        np.testing.assert_array_equal(x.grad.float().cpu().numpy(), np.ones(x.shape))
    assert jt.core.backend_fallback_count() == before


def test_ordered_expansion_survives_attention(monkeypatch):
    """A single visible key makes each incoming V gradient exactly the seed."""
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_HEAD_GRAD", "1")
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        options = dict(device="cuda", dtype=torch.bfloat16)
        query = torch.zeros((1, 14, 1, 64), **options)
        key = torch.zeros((1, 2, 1, 64), **options)
        value = torch.ones((1, 2, 1, 64), requires_grad=True, **options)

        def expand(tensor):
            return tensor[:, :, None].expand(1, 2, 7, 1, 64).reshape(1, 14, 1, 64)

        repeated = expand(value)
        output = torch.nn.functional.scaled_dot_product_attention(
            query, expand(key), repeated, dropout_p=0.0)
        seed = np.zeros((1, 2, 7, 1, 64), dtype=np.float32)
        seed[:, :, 0] = 2 ** 25
        seed[:, :, 1] = 1
        seed[:, :, 4] = -(2 ** 25)
        grad = torch.tensor(seed.reshape(1, 14, 1, 64), **options)
        expanded_grad, merged = torch.autograd.grad(
            output, (repeated, value), grad_outputs=grad)
        assert torch.equal(expanded_grad, grad)
        assert torch.equal(merged, torch.ones_like(value))
    assert jt.core.backend_fallback_count() == before


def test_six_heads_accumulate_fp32_lanes_in_order(monkeypatch):
    from jittor.nn.functional.attention import _expand_heads
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_HEAD_GRAD", "1")
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        v = torch.ones((1, 2, 1, 8), requires_grad=True, device="cuda")
        q = torch.ones((1, 12, 1, 8), device="cuda")
        expanded = _expand_heads(q, v, "value")
        seed = np.zeros((1, 2, 6, 1, 8), dtype=np.float32)
        seed[:, :, 0] = 2**26
        seed[:, :, 2] = -(2**26)
        seed[:, :, 3] = 1.0
        expanded.backward(torch.tensor(seed.reshape(1, 12, 1, 8), device="cuda"))
        np.testing.assert_array_equal(v.grad.cpu().numpy(), np.ones(v.shape))
    assert jt.core.backend_fallback_count() == before
