import math


def test_mixed_norm_cuda(monkeypatch):
    import jittor as jt
    import torch

    monkeypatch.setenv("JITTOR_TORCH_MIXED_NORM", "1")
    with jt.flag_scope(use_cuda=1):
        parameters = []
        for dtype, data in [(torch.bfloat16, [512., 32.]), (torch.float32, [3., 4.])]:
            grad = torch.tensor(data, device="cuda", dtype=dtype)
            parameter = torch.nn.Parameter(torch.zeros_like(grad))
            parameter.grad = grad
            parameters.append(parameter)
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
        # sqrt(512**2 + 32**2) rounds to 512 in BF16.
        assert norm.is_cuda and norm.dtype == torch.float32
        assert abs(norm.item() - math.sqrt(512**2 + 25)) < 1e-4
        assert parameters[0].grad.dtype == torch.bfloat16
