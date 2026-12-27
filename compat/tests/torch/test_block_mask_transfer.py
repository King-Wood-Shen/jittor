import pytest
import torch
from torch.nn.attention.flex_attention import BlockMask


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_block_mask_transfer():
    counts = torch.ones((1, 1, 1), dtype=torch.int32)
    indices = torch.zeros((1, 1, 1, 1), dtype=torch.int32)
    def causal(b, h, q, k):
        return q >= k

    args = ((16, 16), counts, indices, None, None, counts, indices,
            None, None, (16, 16), causal)
    original = BlockMask(*args)
    moved = original.to("cuda")
    assert moved.mask_mod is causal and moved.BLOCK_SIZE == (16, 16)
    for key in ("kv_num_blocks", "kv_indices", "q_num_blocks", "q_indices"):
        src, dst = getattr(original, key), getattr(moved, key)
        assert src.device.type == "cpu" and dst.is_cuda
        assert torch.equal(src, dst.cpu())
    assert moved.full_q_indices is None and moved.full_kv_num_blocks is None
    with pytest.raises(ValueError):
        BlockMask(*args[:3], counts, *args[4:])
