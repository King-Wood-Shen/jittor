"""PIL inputs must retain Pillow's pixel and geometry semantics."""


def test_pil_resize_bicubic_preserves_image_and_size_order():
    from PIL import Image
    from torchvision.transforms import functional as F
    image = Image.frombytes("RGB", (9, 6), bytes(range(162)))
    actual = F.resize(image, [3, 5], interpolation=F.InterpolationMode.BICUBIC)
    assert isinstance(actual, Image.Image)
    assert actual.size == (5, 3)
    assert actual.tobytes() == image.resize((5, 3), Image.Resampling.BICUBIC).tobytes()
    assert F.resize(image, [4]).size == (6, 4)
    assert F.resize(image, 4, max_size=5).size == (5, 3)
    assert F.resize(image, [6, 9]) is image
