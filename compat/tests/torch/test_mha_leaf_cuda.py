def test_mha_leaf_cuda():
    import torch

    assert torch.cuda.is_available()
    original = torch.get_default_dtype()
    try:
        for default in (torch.float32, torch.bfloat16):
            torch.set_default_dtype(default)
            for explicit in (None, torch.float32):
                layer = torch.nn.MultiheadAttention(16, 4, batch_first=True, dtype=explicit)
                for p in (layer.out_proj.weight, layer.out_proj.bias):
                    assert isinstance(p, torch.nn.Parameter)
                    assert p.dtype == (explicit or default) and p.is_leaf
                    p.requires_grad = False
                    assert not p.requires_grad
                layer.cuda()
                x = torch.ones((1, 4, 16), device="cuda", dtype=explicit or default)
                assert layer.out_proj(x).is_cuda
    finally:
        torch.set_default_dtype(original)
