"""Single-image grids need Tensor.cumsum with an explicit CUDA dtype."""


def test_single_grid_repeat_preserves_tensor_for_typed_cuda_scan():
    import pytest
    import torch
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    grid = torch.tensor([[1, 4, 6]], dtype=torch.int64, device="cuda").cpu()
    areas = torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0])
    lengths = areas.to("cuda").cumsum(dim=0, dtype=torch.int32)
    assert isinstance(areas, torch.Tensor)
    assert areas.device == grid.device and areas.dtype == grid.dtype
    assert lengths.is_cuda and lengths.dtype == torch.int32
    assert lengths.tolist() == [24]
