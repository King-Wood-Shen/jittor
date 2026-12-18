"""Check NCHW axis order and cubic border taps at half-pixel offsets."""


def test_bicubic_border_cuda():
    import torch
    from torch.nn.functional import grid_sample

    x = torch.arange(8, device="cuda", dtype=torch.float32).reshape(1, 1, 2, 4)
    grid = torch.tensor([[[[-1., -1.], [0., 0.], [1., 1.], [1., -1.]]]], device="cuda")
    for corners, values in [(True, [0., 3.5, 7., 3.]), (False, [-0.46875, 3.5, 7.46875, 2.71875])]:
        y = grid_sample(x, grid, mode="bicubic", padding_mode="border", align_corners=corners)
        assert y.is_cuda and tuple(y.shape) == (1, 1, 1, 4)
        assert y.flatten().tolist() == values
