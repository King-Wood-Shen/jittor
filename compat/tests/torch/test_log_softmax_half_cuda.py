"""FP16 log-softmax must not round the normalizer or the subtrahend early."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_half_log_softmax_rounds_only_at_store():
    x = torch.tensor([[0.427490234375, 0.3662109375],
                      [0.0399169921875, -0.1751708984375]],
                     device="cuda", dtype=torch.float16, requires_grad=True)
    y = torch.nn.functional.log_softmax(x, dim=-1)
    expected = torch.tensor([[-0.6630859375, -0.72412109375],
                             [-0.59130859375, -0.806640625]],
                            dtype=torch.float16, device="cuda")
    assert torch.equal(y, expected)
    weights = torch.tensor([[-8192., 0.], [0., -8192.]], device="cuda", dtype=torch.float16)
    grad, = torch.autograd.grad(y, x, grad_outputs=weights)
    expected_grad = torch.tensor([[-3970., 3972.], [4536., -4536.]], device="cuda", dtype=torch.float16)
    assert torch.equal(grad, expected_grad)
