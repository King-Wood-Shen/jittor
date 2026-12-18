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


def test_pil_resize_pad_cuda():
    import torch
    from PIL import Image
    from torchvision.transforms import functional as F

    assert torch.cuda.is_available()
    image = Image.new("RGB", (768, 768), (4, 5, 6))
    resized = F.resize(image, [672, 672])
    assert resized.size == (672, 672)
    unchanged = F.pad(resized, [0, 0, 0, 0], fill=[255, 255, 255])
    assert unchanged.tobytes() == resized.tobytes()
    padded = F.pad(resized, [1, 2, 3, 4], fill=[255, 255, 255])
    assert padded.size == (676, 678)
    assert padded.getpixel((0, 1)) == (255, 255, 255)
    assert padded.getpixel((1, 2)) == (4, 5, 6)
    assert F.pad(image, 1, fill=7).getpixel((0, 0)) == (7, 7, 7)
    x = torch.ones((1, 2, 2), device="cuda")
    y = F.pad(x, [1, 2, 3, 4])
    assert y.device == x.device and tuple(y.shape) == (1, 8, 6)
    assert y.sum().item() == 4
