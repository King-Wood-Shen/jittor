"""Check mixed Python and tensor dimensions in torch.broadcast_to."""


def test_broadcast_tensor_shape(device='cuda'):
    import torch
    import pytest

    source = torch.arange(20, device=device).reshape(20, 1, 1)
    shape = (20, torch.tensor(20, device=device), torch.tensor(36, device=device))
    result = torch.broadcast_to(source, shape)
    assert tuple(result.shape) == (20, 20, 36)
    assert result.reshape(-1).tolist() == [i for i in range(20) for _ in range(720)]
    x = torch.tensor([[1.], [2.]], device=device, requires_grad=True)
    x.broadcast_to([2, torch.tensor(3, device=device)]).sum().backward()
    assert x.grad.tolist() == [[3.], [3.]]
    for bad in (torch.tensor(3.5, device=device), torch.tensor([2, 3], device=device)):
        with pytest.raises(TypeError):
            torch.broadcast_to(x, (2, bad))
