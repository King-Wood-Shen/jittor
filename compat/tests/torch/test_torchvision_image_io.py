"""Public host image decoding contracts, also runnable in a CUDA test job.

Pillow owns compressed-byte decoding; expected PNG pixels come from the source
arrays, not from another call through the torchvision facade. These host checks
alone do not establish GPU model inference support.
"""

import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
import jittor as jt
from torchvision.io import ImageReadMode, decode_image, read_image

from _helpers import capability as _test_capability


def _encoded(pixels, mode, image_format="PNG", **options):
    output = io.BytesIO()
    Image.fromarray(pixels, mode=mode).save(output, format=image_format, **options)
    return output.getvalue()


def _byte_tensor(encoded):
    return torch.tensor(np.frombuffer(encoded, dtype=np.uint8).copy(),
                        dtype=torch.uint8, device="cpu")


class TestTorchvisionImageIO(unittest.TestCase):
    def assert_pixels(self, actual, expected):
        self.assertIsInstance(actual, torch.Tensor)
        self.assertEqual(actual.dtype, torch.uint8)
        self.assertEqual(actual.device.type, "cpu")
        if expected.ndim == 2:
            expected = expected[:, :, None]
        np.testing.assert_array_equal(actual.numpy(), expected.transpose(2, 0, 1))

    def test_png_tensor_path_and_color_modes(self):
        rgb = np.array([[[0, 11, 255], [14, 128, 90], [255, 127, 1]],
                        [[87, 3, 24], [9, 13, 17], [33, 66, 99]]], dtype=np.uint8)
        encoded = _encoded(rgb, "RGB")
        self.assert_pixels(decode_image(_byte_tensor(encoded)), rgb)
        self.assert_pixels(decode_image(_byte_tensor(encoded), mode="RGB"), rgb)
        # Fixed independent values from the libpng truncating luminance rule;
        # include chromatic pixels where Pillow's RGB->L rounds differently.
        gray = np.array([[35, 89, 150], [30, 12, 59]], dtype=np.uint8)
        self.assert_pixels(decode_image(_byte_tensor(encoded), "GRAY"), gray)
        rgba = np.concatenate([rgb, np.full((2, 3, 1), 255, dtype=np.uint8)], axis=2)
        self.assert_pixels(decode_image(_byte_tensor(encoded), ImageReadMode.RGB_ALPHA), rgba)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(encoded)
            for result in (read_image(path, mode=ImageReadMode.RGB),
                           decode_image(str(path), mode="RGB")):
                self.assert_pixels(result, rgb)

    def test_gray_alpha_and_rgb_alpha_modes(self):
        gray = np.array([[0, 17, 255], [128, 53, 9]], dtype=np.uint8)
        alpha = np.array([[255, 0, 91], [44, 67, 200]], dtype=np.uint8)
        la = np.stack([gray, alpha], axis=-1)
        encoded = _byte_tensor(_encoded(la, "LA"))
        self.assert_pixels(decode_image(encoded), la)
        self.assert_pixels(decode_image(encoded, ImageReadMode.GRAY), gray)
        self.assert_pixels(decode_image(encoded, "GRAY_ALPHA"), la)
        rgb = np.repeat(gray[:, :, None], 3, axis=-1)
        self.assert_pixels(decode_image(encoded, ImageReadMode.RGB), rgb)
        self.assert_pixels(decode_image(encoded, ImageReadMode.RGBA),
                           np.concatenate([rgb, alpha[:, :, None]], axis=-1))

    def test_palette_is_explicitly_unsupported_and_one_bit_png_expands(self):
        palette = Image.new("P", (2, 1))
        palette.putpalette([0, 11, 255, 90, 17, 3] + [0] * (768 - 6))
        palette.putdata([0, 1])
        palette.info["transparency"] = 1
        output = io.BytesIO()
        palette.save(output, format="PNG")
        with self.assertRaisesRegex(NotImplementedError, "Palette"):
            decode_image(_byte_tensor(output.getvalue()))
        binary = Image.fromarray(np.array([[0, 255]], dtype=np.uint8)).convert("1")
        output = io.BytesIO()
        binary.save(output, format="PNG")
        self.assert_pixels(decode_image(_byte_tensor(output.getvalue())),
                           np.array([[0, 255]], dtype=np.uint8))

    def test_png_exif_orientation_is_opt_in(self):
        rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 degrees clockwise.
        encoded = _byte_tensor(_encoded(rgb, "RGB", exif=exif))
        self.assert_pixels(decode_image(encoded), rgb)
        self.assert_pixels(decode_image(encoded, apply_exif_orientation=True),
                           np.rot90(rgb, k=-1))

    def test_jpeg_pixels_and_alpha_mode_error(self):
        rgb = np.arange(54, dtype=np.uint8).reshape(3, 6, 3) * 4
        encoded = _encoded(rgb, "RGB", "JPEG", quality=95, subsampling=0)
        with Image.open(io.BytesIO(encoded)) as image:
            expected = np.asarray(image.convert("RGB")).copy()
        self.assert_pixels(decode_image(_byte_tensor(encoded), "RGB"), expected)
        with self.assertRaisesRegex(RuntimeError, "alpha"):
            decode_image(_byte_tensor(encoded), "RGBA", apply_exif_orientation=True)

    def test_invalid_inputs_preserve_errors(self):
        # Genuine torchvision 0.28 treats non-tensors as str(input) file paths.
        for invalid in (b"raw bytes", 1, None):
            with self.subTest(value=invalid), self.assertRaises(RuntimeError):
                decode_image(invalid)
        with self.assertRaisesRegex(RuntimeError, "torch.uint8"):
            decode_image(torch.zeros(4, dtype=torch.float32, device="cpu"))
        with self.assertRaisesRegex(RuntimeError, "non empty 1-dimensional"):
            decode_image(torch.zeros((2, 2), dtype=torch.uint8, device="cpu"))
        with self.assertRaisesRegex(RuntimeError, "non empty 1-dimensional"):
            decode_image(_byte_tensor(b""))
        with self.assertRaises(RuntimeError):
            decode_image(_byte_tensor(b"not an image"))
        with self.assertRaisesRegex(KeyError, "UNKNOWN"):
            decode_image(_byte_tensor(b"irrelevant"), "UNKNOWN")
        with self.assertRaises(RuntimeError):
            read_image(None)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                read_image(Path(directory) / "missing.png")

    def test_unsupported_codec_and_depth_are_explicit(self):
        encoded = _encoded(np.zeros((2, 3), dtype=np.uint8), "L", "GIF")
        with self.assertRaisesRegex(NotImplementedError, "PNG and JPEG"):
            decode_image(_byte_tensor(encoded))
        output = io.BytesIO()
        frame = Image.new("RGB", (2, 3), "red")
        frame.save(output, format="PNG", save_all=True,
                   append_images=[Image.new("RGB", (2, 3), "blue")], duration=100)
        with self.assertRaisesRegex(NotImplementedError, "Animated"):
            decode_image(_byte_tensor(output.getvalue()))
        output = io.BytesIO()
        Image.fromarray(np.array([[0, 65535]], dtype=np.uint16)).save(output, format="PNG")
        with self.assertRaisesRegex(NotImplementedError, "16-bit"):
            decode_image(_byte_tensor(output.getvalue()))

    @unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled, "no CUDA")
    def test_cuda_context_keeps_host_decode_and_rejects_device_bytes(self):
        rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        encoded = _encoded(rgb, "RGB")
        cpu_input = _byte_tensor(encoded)
        with jt.flag_scope(use_cuda=1):
            actual = decode_image(cpu_input, "RGB")
            self.assert_pixels(actual, rgb)
            self.assertEqual(jt.flags.use_cuda, 1)
            device_input = cpu_input.cuda()
            jt.sync([device_input])
            self.assertEqual(device_input.device.type, "cuda")
            with self.assertRaisesRegex(RuntimeError, "CPU encoded image"):
                decode_image(device_input, "RGB")


if __name__ == "__main__":
    unittest.main()
