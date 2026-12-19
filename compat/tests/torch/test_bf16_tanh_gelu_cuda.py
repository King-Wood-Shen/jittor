import torch
import torch.nn.functional as F


def test_bf16_tanh_gelu_rounds_once_cuda():
    x = torch.arange(-512, 513, device='cuda', dtype=torch.float32).to(torch.bfloat16)
    x = (x.float() / 128).to(torch.bfloat16)
    with torch.no_grad():
        actual = F.gelu(x, approximate='tanh')
        expected = F.gelu(x.float(), approximate='tanh').to(torch.bfloat16)
    assert actual.is_cuda and actual.dtype == x.dtype
    assert torch.equal(actual, expected)
