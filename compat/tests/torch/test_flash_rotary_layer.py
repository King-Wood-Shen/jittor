import pytest
import torch


@pytest.mark.parametrize("interleaved,expected", [(False, [-3., -4., 1., 2.]),
                                                   (True, [-2., 1., -4., 3.])])
def test_rotary_layer_dense_offset(interleaved, expected):
    from flash_attn.layers.rotary import apply_rotary_emb
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor([1., 2., 3., 4.], device=device).reshape(1, 1, 1, 4)
    cos = torch.tensor([[1., 1.], [0., 0.]], device=device)
    sin = 1 - cos
    y = apply_rotary_emb(x, cos, sin, interleaved, False, 1)
    assert y.device.type == device
    assert y.reshape(-1).tolist() == expected
    assert x.reshape(-1).tolist() == [1., 2., 3., 4.]
