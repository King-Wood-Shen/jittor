import jittor as jt
import numpy as np
import torch


def test_dense_rotary_inference(monkeypatch):
    monkeypatch.setenv("JITTOR_TORCH_DENSE_ROTARY_FMA", "1")
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        from flash_attn.layers.rotary import apply_rotary_emb
        rng = np.random.default_rng(41)
        a = rng.standard_normal((2, 13, 3, 72)).astype("f")
        angles = rng.standard_normal((13, 36)).astype("f")
        c, s = np.cos(angles), np.sin(angles)
        x, cos, sin = [torch.tensor(t, device="cuda") for t in (a, c, s)]
        y = apply_rotary_emb(x, cos, sin)
        other = np.concatenate((-a[..., 36:], a[..., :36]), axis=-1)
        prod = other * np.tile(s, 2)[:, None, :]
        target = a.astype("d") * np.tile(c, 2)[:, None, :] + prod
        assert y.is_cuda and y.dtype == x.dtype
        np.testing.assert_array_equal(y.cpu().numpy(), target.astype("f"))
