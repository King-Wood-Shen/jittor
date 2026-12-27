import pytest
import torch


def test_aten_mm_packet():
    packet = torch.ops.aten.mm
    assert packet is torch.ops.aten.mm.default
    assert packet.overloads() == ["default"]
    assert not hasattr(packet, "dtype")
    assert not hasattr(packet, "out")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_aten_mm_cuda():
    left = torch.tensor([[2., 3.]], device="cuda", requires_grad=True)
    right = torch.tensor([[4.], [5.]], device="cuda")
    value = torch.ops.aten.mm.default(left, right)
    assert value.is_cuda and value.item() == 23.
    grad, = torch.autograd.grad(value.sum(), left)
    assert torch.equal(grad, right.T)
    with pytest.raises(RuntimeError):
        torch.ops.aten.mm(left[0], right)
