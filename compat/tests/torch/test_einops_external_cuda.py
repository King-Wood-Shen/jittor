"""Check spatial tiling and repetition using the external dispatcher."""


def test_external_einops_cuda():
    import torch
    from einops import rearrange, repeat

    x = torch.arange(48, device="cuda").reshape(2, 4, 6)
    tiles = rearrange(x, "c (a h) (b w) -> (a b) c h w", h=2, w=3)
    assert tuple(tiles.shape) == (4, 2, 2, 3)
    assert tiles.is_cuda
    for i in range(4):
        y, z = divmod(i, 2)
        assert torch.equal(tiles[i], x[:, 2*y:2*y+2, 3*z:3*z+3])
    copies = repeat(tiles, "n c h w -> n k c h w", k=2)
    assert copies.is_cuda
    assert torch.equal(copies[:, 0], tiles)
    assert torch.equal(copies[:, 1], tiles)
