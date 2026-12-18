def test_pil_resize_cuda():
    import io

    import torch
    from PIL import Image
    from torchvision.transforms import functional as F

    assert torch.cuda.is_available()
    image = Image.frombytes("RGB", (8, 6), bytes(range(144)))
    png = io.BytesIO()
    image.save(png, format="PNG")
    png.seek(0)
    opened = Image.open(png)
    for size, target, opts in [([4, 9], (9, 4), {}), (3, (4, 3), {}),
                               ([6], (7, 5), {"max_size": 7})]:
        resized = F.resize(opened, size, interpolation=F.InterpolationMode.BICUBIC,
                           antialias=True, **opts)
        assert resized.size == target
        assert resized.tobytes() == image.resize(target, Image.Resampling.BICUBIC).tobytes()
    x = torch.ones(3, 6, 8, device="cuda")
    y = F.resize(x, [4, 9], interpolation=F.InterpolationMode.NEAREST)
    assert y.is_cuda and tuple(y.shape) == (3, 4, 9)
    assert y.sum().item() == 108
