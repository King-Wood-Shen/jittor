import torch


def test_zero_init_meta_and_allocated_bias():
    bias = torch.nn.Parameter(torch.empty(16, dtype=torch.bfloat16, device="meta"))
    assert torch.nn.init.zeros_(bias) is bias
    assert bias.is_meta and bias.requires_grad and tuple(bias.shape) == (16,)
    assert bias.dtype == torch.bfloat16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actual = torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16, device=device))
    assert torch.nn.init.zeros_(actual) is actual
    assert actual.device.type == device and actual.requires_grad
    assert actual.float().abs().sum().item() == 0
