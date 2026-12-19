"""CUDA FP32 inputs where the two rounded operations differ from rsqrtf."""


def test_rsqrt_inference_cuda():
    import torch

    with torch.no_grad():
        x = torch.tensor([0.8433059453964233, 3.5663344860076904,
                          0.6056363582611084, 0.5928711891174316],
                         dtype=torch.float32, device='cuda')
        expected = [1.0889486074447632, 0.5295280814170837,
                    1.28497314453125, 1.2987327575683594]
        actual = torch.rsqrt(x)
        assert actual.is_cuda and actual.dtype == x.dtype
        assert actual.tolist() == expected
