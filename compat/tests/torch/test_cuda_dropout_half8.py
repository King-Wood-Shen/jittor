"""CUDA contracts for the explicitly selected, aligned float16 dropout path."""
import struct

import numpy as np
import pytest
import torch


def _values(t):
    assert t.is_cuda and t.dtype == torch.float16
    return t.detach().float().cpu().numpy().copy()


def _offset():
    raw = torch.cuda.get_rng_state().cpu().numpy().tobytes()
    if raw.startswith(b'JTCURAND'):
        version, seed, offset = struct.unpack('<IQq', raw[8:])
        assert version == 2
    else:
        seed, offset = struct.unpack('<Qq', raw[:16])
    assert seed == 42
    return offset


def trial(n, reentrant):
    from torch.utils.checkpoint import checkpoint
    base = np.arange(n, dtype=np.int32)
    source = ((base % 97 + 1) / 73).astype(np.float16)
    grad = ((base % 79 - 37) / 63).astype(np.float16)
    x = torch.tensor(source, device='cuda', requires_grad=True)
    g = torch.tensor(grad, device='cuda')
    torch.cuda.manual_seed(42)
    initial = torch.cuda.get_rng_state().clone()
    assert _offset() == 0

    def f(z):
        return torch.nn.functional.dropout(z, p=.05, training=True)

    y = f(x) if reentrant is None else checkpoint(
        f, x, use_reentrant=reentrant, preserve_rng_state=True)
    values = _values(y)
    first = _offset()
    assert first > 0
    y.backward(g)
    dx = _values(x.grad)
    assert _offset() == first
    keep = values != 0
    factor = np.float32(1) / np.float32(.95)
    for actual, inp in [(values, source), (dx, grad)]:
        expected = (inp.astype(np.float32) * keep * factor).astype(np.float16)
        np.testing.assert_array_equal(actual, expected.astype(np.float32))
    second = _values(f(x.detach()))
    assert _offset() == first * 2
    torch.cuda.set_rng_state(initial)
    np.testing.assert_array_equal(_values(f(x.detach())), values)
    assert _offset() == first
    return values, dx, second, first


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA Philox')
@pytest.mark.parametrize('reentrant', [None, False, True])
def test_fp16_aligned_dropout(monkeypatch, reentrant):
    monkeypatch.setenv('JITTOR_TORCH_FP16_DROPOUT_VEC8', '1')
    out = trial(4096, reentrant)
    assert np.any(out[0] != out[2])
