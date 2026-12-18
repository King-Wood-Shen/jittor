def test_scalar_mask_placement_cuda():
    import jittor as jt
    import torch
    from jittor.compat.torch.frontend import tensor_frontend

    for src, other in (("cpu", "cuda"), ("cuda", "cpu")):
        idx = torch.arange(26, device=src) - 18
        ambient = torch.ones(1, device=other)
        with tensor_frontend(torch.Tensor, like=ambient, default_placement=False):
            original = jt.core._current_tensor_placement()
            idx[idx < 0] = 0
            idx[idx > 4] = 4
            assert idx.device.type == src and idx.dtype == torch.int64
            assert jt.core._current_tensor_placement() == original
            assert idx.tolist() == [max(0, min(4, n - 18)) for n in range(26)]
