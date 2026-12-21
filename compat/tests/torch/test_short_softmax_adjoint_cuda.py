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
