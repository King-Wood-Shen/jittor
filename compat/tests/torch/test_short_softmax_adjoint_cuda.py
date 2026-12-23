import jittor as jt
import numpy as np
import torch


def test_short_softmax_gradient(monkeypatch):
    monkeypatch.setenv("JITTOR_TORCH_WARP_SOFTMAX_GRAD", "1")
    rng = np.random.default_rng(77)
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        for width in (32, 71, 128, 513, 1024):
            a, b = [rng.standard_normal((3, width)).astype("f") for _ in range(2)]
            x = torch.tensor(a, device="cuda", requires_grad=True)
            y = torch.nn.functional.softmax(x, dim=-1, dtype=torch.float32)
            y.backward(torch.tensor(b, device="cuda"))
            p = y.detach().cpu().numpy()
            products = p * b
            lanes = np.zeros((3, 32), dtype=np.float32)
            for i in range(0, width, 32):
                chunk = products[:, i:i + 32]
                lanes[:, :chunk.shape[1]] += chunk
            for half in (16, 8, 4, 2, 1):
                lanes = lanes[:, :half] + lanes[:, half:]
            expected = (products - p.astype(np.float64) * lanes).astype("f")
            assert x.grad.is_cuda
            np.testing.assert_array_equal(x.grad.cpu().numpy(), expected)
    assert jt.core.backend_fallback_count() == before


def test_block_softmax_gradient(monkeypatch):
    monkeypatch.setenv("JITTOR_TORCH_WARP_SOFTMAX_GRAD", "1")
    rng = np.random.default_rng(533)
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        for width in (1028, 1204, 1536, 2048):
            a, b = [rng.standard_normal((3, width)).astype("f") for _ in range(2)]
            x = torch.tensor(a, device="cuda", requires_grad=True)
            y = torch.nn.functional.softmax(x, dim=-1, dtype=torch.float32)
            y.backward(torch.tensor(b, device="cuda"))
            p = y.detach().cpu().numpy()
            products = p * b
            padded = np.pad(products, ((0, 0), (0, 2048 - width)))
            lanes = np.zeros((3, 256), dtype=np.float32)
            for group in padded.reshape(3, 2, 256, 4).transpose(1, 3, 0, 2):
                for values in group:
                    lanes += values
            for size in (32, 8):
                lanes = lanes.reshape(3, -1, size)
                while lanes.shape[-1] > 1:
                    left, right = np.split(lanes, 2, axis=-1)
                    lanes = left + right
            expected = (products - p.astype(np.float64) * lanes.reshape(3, 1)).astype("f")
            assert x.grad.is_cuda
            np.testing.assert_array_equal(x.grad.cpu().numpy(), expected)
    assert jt.core.backend_fallback_count() == before
