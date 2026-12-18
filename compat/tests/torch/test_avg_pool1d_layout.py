"""Unbatched pooling must not introduce a hidden write-through dimension."""


def test_avg_pool1d_layout():
    import torch
    pool = torch.nn.AvgPool1d(2, stride=2)
    x = torch.arange(14, device='cuda', dtype=torch.float32).reshape(2, 7).detach().requires_grad_(True)
    pooled = pool(x)
    assert pooled.tolist() == [[0.5, 2.5, 4.5], [7.5, 9.5, 11.5]]
    assert pool(x.unsqueeze(0)).tolist() == [pooled.tolist()]
    pooled.sum().backward()
    assert x.grad.tolist() == [[0.5] * 6 + [0.0]] * 2
    with torch.no_grad():
        y = pool(x)
        assert y.transpose_(0, 1) is y
        assert y.tolist() == [[0.5, 7.5], [2.5, 9.5], [4.5, 11.5]]
        z = torch.ones((1049, 1280), device='cuda', dtype=torch.bfloat16)
        result = pool(z.transpose(0, 1)).transpose_(0, 1)
        assert tuple(result.shape) == (524, 1280)
        assert float(result.float().sum().item()) == 524 * 1280
