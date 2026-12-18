"""Window offsets in Qwen2.5-VL are explicitly placed on the pixel device."""


def test_window_boundaries_follow_cuda_input():
    import pytest
    import torch
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    offsets = torch.tensor([0, 64, 64, 128, 144], dtype=torch.int32, device="cuda")
    with torch.device("cpu"):
        direct = torch.unique_consecutive(offsets)
        named = torch.unique_consecutive(input=offsets)
    for result in (direct, named):
        assert result.device == offsets.device
        assert result.dtype == offsets.dtype
        assert result.tolist() == [0, 64, 128, 144]
