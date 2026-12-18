def test_meta_param_data_cuda():
    import torch

    assert torch.cuda.is_available()
    for device in ("cuda", "meta"):
        p = torch.nn.Parameter(torch.ones((2, 3), device=device, dtype=torch.bfloat16))
        data = p.data
        assert not data.requires_grad and p.requires_grad
        rhs = data.to(torch.float32)
        p.data = rhs
        assert not rhs.requires_grad and p.requires_grad and p.is_leaf
        assert p.dtype == torch.float32 and tuple(p.shape) == (2, 3)
        if device == "meta":
            assert p.is_meta and p.data.data_ptr() == 0
        else:
            assert p.is_cuda and p.sum().item() == 6
