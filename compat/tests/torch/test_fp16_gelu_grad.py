"""Compare exact GELU to the uncontracted FP32 reference on half inputs."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("strided", [False, True])
def test_fp16_exact_gelu_backward_rounding(strided):
    width = 2304 if strided else 1152
    source = torch.linspace(-4, 4, 17 * width, device="cuda").reshape(17, width)
    x = source.half().detach().requires_grad_()
    v = x[:, :1152] if strided else x
    dy = torch.linspace(.1, 1.1, v.numel(), device="cuda").reshape(v.shape).half()
    y = torch.nn.functional.gelu(v)
    y.backward(dy)
    t = v.detach().float()
    cdf = .5 * (1 + torch.erf(t * .7071067811865476))
    pdf = .3989422804014327 * torch.exp(-.5 * t * t)
    # Materialize the product to keep the reference independent of fusion.
    product = (t * pdf).cpu().numpy().copy()
    expected = (dy.float() * (cdf + torch.tensor(product, device="cuda"))).half()
    assert torch.equal(x.grad[:, :1152], expected)
    if strided:
        assert torch.count_nonzero(x.grad[:, 1152:]).item() == 0
