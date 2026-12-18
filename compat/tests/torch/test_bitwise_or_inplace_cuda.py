def test_bitwise_or_inplace_cuda():
    import pytest
    import torch

    mask = torch.tensor([[True, False], [False, False]], device="cuda")
    alias = mask.detach()
    past = torch.tensor([[False, True]], device="cuda")
    assert mask.bitwise_or_(past) is mask
    assert mask.is_cuda and mask.dtype == torch.bool
    assert alias.tolist() == mask.tolist() == [[True, True], [False, True]]
    with pytest.raises(RuntimeError):
        past.bitwise_or_(mask)
    assert past.tolist() == [[False, True]]

    flags = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    assert flags.bitwise_or_(flags.flip(0)).tolist() == [3, 3]
    assert flags.dtype == torch.int32
