import torch
from torch.nn import functional as F


def test_detached_embedding_initialization():
    for device in ("meta", "cuda" if torch.cuda.is_available() else "cpu"):
        weight = torch.nn.Parameter(torch.empty((32, 8), device=device))
        data = weight.data
        assert not data.requires_grad and data.device.type == device
        assert data.uniform_(-1 / 32, 1 / 32) is data
        weight.data = F.normalize(weight.data, p=2, dim=-1)
        assert weight.requires_grad and weight.device.type == device
        assert tuple(weight.shape) == (32, 8)
        if device != "meta":
            error = (weight.square().sum(-1) - 1).abs().max()
            assert error.item() < 1e-5
