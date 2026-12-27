import pytest
import torch


def test_assert_packet():
    packet = torch.ops.aten._assert_async
    assert packet.overloads() == ["default"]
    assert not hasattr(packet, "msg")
    assert packet is packet.default
    with pytest.raises(TypeError):
        packet(True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_assert_cuda():
    op = torch.ops.aten._assert_async.default
    assert op(torch.tensor([True], device="cuda")) is None
    with pytest.raises(RuntimeError, match="failed"):
        op(torch.tensor([False], device="cuda"))
    with pytest.raises(RuntimeError, match="single element"):
        op(torch.tensor([1, 1], device="cuda"))
