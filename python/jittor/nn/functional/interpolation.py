"""Image interpolation operations exposed through :mod:`jittor.nn`."""

import jittor as jt
from jittor._runtime.dispatch import try_dispatch
from ._layout import channels_last_source, channels_last_view, records_no_grad


def _bicubic(x, a, func):
    # normal ver
    if func == 1:
        return (a + 2) * (jt.abs(x) ** 3) - (a + 3) * (x**2) + 1
    if func == 2:
        return a * (jt.abs(x) ** 3) - 5 * a * (x**2) + 8 * a * jt.abs(x) - 4 * a
    return 0


class _ChannelsLast:
    """[N, H, W, C] storage, sampled through NCHW index lists.

    `_interpolate` indexes an image as (n, c, x, y); this answers the same
    samples from the NHWC tensor a channels-last activation is a view of, so
    the result comes out NHWC too, laid out for the next convolution.
    """

    def __init__(self, source):
        self.source = source
        n, h, w, c = source.shape
        self.shape = (n, c, h, w)

    @staticmethod
    def _nhwc(index):
        n, c, x, y = index
        return [n, x, y, c]

    def reindex(self, index):
        return self.source.reindex(self._nhwc(index))

    def reindex_var(self, index):
        return self.source.reindex_var(self._nhwc(index))


def _interpolate(img, x, y, ids, mode):
    if mode == "nearest":
        return img.reindex([*ids, x.floor_int(), y.floor_int()])
    if mode == "bilinear":
        fx, fy = x.floor_int(), y.floor_int()
        cx, cy = fx + 1, fy + 1
        dx, dy = x - fx, y - fy
        a = img.reindex_var([*ids, fx, fy])
        b = img.reindex_var([*ids, cx, fy])
        c = img.reindex_var([*ids, fx, cy])
        d = img.reindex_var([*ids, cx, cy])
        dnx, dny = 1 - dx, 1 - dy
        ab = dx * b + dnx * a
        cd = dx * d + dnx * c
        return ab * dny + cd * dy
    if mode == "bicubic":  # ugly ver.
        n, c, h, w = img.shape
        fx, fy = x.floor_int(), y.floor_int()
        dix, diy = x - fx, y - fy
        ax, ay = _bicubic(dix + 1, -0.75, 2), _bicubic(diy + 1, -0.75, 2)
        bx, by = _bicubic(dix, -0.75, 1), _bicubic(diy, -0.75, 1)
        cx, cy = _bicubic(1 - dix, -0.75, 1), _bicubic(1 - diy, -0.75, 1)
        dx, dy = _bicubic(2 - dix, -0.75, 2), _bicubic(2 - diy, -0.75, 2)
        afx = jt.maximum(jt.minimum(fx - 1, h - 1), 0)
        afy = jt.maximum(jt.minimum(fy - 1, w - 1), 0)
        bfx = jt.maximum(jt.minimum(fx, h - 1), 0)
        bfy = jt.maximum(jt.minimum(fy, w - 1), 0)
        cfx = jt.maximum(jt.minimum(fx + 1, h - 1), 0)
        cfy = jt.maximum(jt.minimum(fy + 1, w - 1), 0)
        dfx = jt.maximum(jt.minimum(fx + 2, h - 1), 0)
        dfy = jt.maximum(jt.minimum(fy + 2, w - 1), 0)
        a = ax * (
            img.reindex_var([*ids, afx, afy]) * ay
            + img.reindex_var([*ids, afx, bfy]) * by
            + img.reindex_var([*ids, afx, cfy]) * cy
            + img.reindex_var([*ids, afx, dfy]) * dy
        )
        b = bx * (
            img.reindex_var([*ids, bfx, afy]) * ay
            + img.reindex_var([*ids, bfx, bfy]) * by
            + img.reindex_var([*ids, bfx, cfy]) * cy
            + img.reindex_var([*ids, bfx, dfy]) * dy
        )
        c = cx * (
            img.reindex_var([*ids, cfx, afy]) * ay
            + img.reindex_var([*ids, cfx, bfy]) * by
            + img.reindex_var([*ids, cfx, cfy]) * cy
            + img.reindex_var([*ids, cfx, dfy]) * dy
        )
        d = dx * (
            img.reindex_var([*ids, dfx, afy]) * ay
            + img.reindex_var([*ids, dfx, bfy]) * by
            + img.reindex_var([*ids, dfx, cfy]) * cy
            + img.reindex_var([*ids, dfx, dfy]) * dy
        )
        return a + b + c + d
    raise ValueError("unsupported interpolation mode: {}".format(mode))


def _bicubic_aa_float_weights(input_size, output_size):
    """Separable FP32 bicubic coefficients for host image preprocessing."""
    import math
    import numpy as np

    f = np.float32
    scale = f(input_size / output_size)
    stretch = max(scale, f(1))
    support = f(2) * stretch
    width = 2 * math.ceil(support) + 1
    center = scale * (np.arange(output_size, dtype=f)[:, None] + f(.5))
    first = np.maximum(0, (center - support + f(.5)).astype(np.int32))
    stop = np.minimum(input_size, (center + support + f(.5)).astype(np.int32))
    taps = first + np.arange(width, dtype=np.int32)
    distance = np.abs(taps.astype(f) - center + f(.5)) * (f(1) / stretch)

    # Round once per multiply-add, including the final cubic term.
    def mad(a, b, c):
        return (a.astype(np.float64) * b + c).astype(f)

    near = mad(mad(distance, f(1.5), f(-2.5)) * distance, distance, f(1))
    far = mad(mad(mad(distance, f(-.5), f(2.5)), distance, f(-4)), distance, f(2))
    values = np.where(distance < 1, near, np.where(distance < 2, far, f(0)))
    values[taps >= stop] = 0
    total = np.cumsum(values, axis=1)[:, -1:]
    values /= np.where(total == 0, f(1), total)
    return np.minimum(taps, input_size - 1), values, None


def _antialias_weights(input_size, output_size, mode, integer, dtype, align_corners):
    import math
    import numpy as np

    scale = (
        ((input_size - 1) / (output_size - 1) if output_size > 1 else 0.0)
        if align_corners
        else input_size / output_size
    )
    stretch = max(scale, 1.0)
    support = (2 if mode == "bicubic" else 1) * stretch
    width = 2 * math.ceil(support) + 1
    indices = np.zeros((output_size, width), dtype=np.int32)
    weights = np.zeros((output_size, width), dtype=np.float64)
    for destination in range(output_size):
        center = scale * (destination + 0.5)
        start = max(0, int(center - support + 0.5))
        stop = min(input_size, int(center + support + 0.5))
        count = min(width, max(0, stop - start))
        total = 0.0
        for tap in range(count):
            distance = abs((start + tap - center + 0.5) / stretch)
            if mode == "bilinear":
                value = max(0.0, 1 - distance)
            elif distance < 1:
                value = ((1.5 * distance - 2.5) * distance) * distance + 1
            elif distance < 2:
                value = ((-0.5 * distance + 2.5) * distance - 4) * distance + 2
            else:
                value = 0.0
            weights[destination, tap] = value
            total += value
        if total:
            weights[destination, :count] /= total
        indices[destination] = np.minimum(start + np.arange(width), input_size - 1)
    if not integer:
        return indices, weights.astype(dtype), None
    peak = weights.max()
    bits = 0
    while bits < 22 and int(0.5 + peak * (1 << (bits + 1))) < (1 << 15):
        bits += 1
    scaled = weights * (1 << bits)
    integers = np.where(scaled < 0, np.ceil(scaled - 0.5), np.floor(scaled + 0.5)).astype(np.int32)
    return indices, integers, bits


def _antialias_resize(img, size, mode, align_corners):
    """Separable AA filtering; image values and gradients stay on the input device."""
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like

    dtype = dtype_name(img.dtype)
    integer = dtype == "uint8"
    if not integer and dtype not in ("float16", "bfloat16", "float32", "float64"):
        raise RuntimeError("antialiased resize requires a floating or uint8 image")
    with device_scope_like(img):
        value = img if integer or dtype in ("float32", "float64") else img.float32()
        for axis, length in ((3, size[1]), (2, size[0])):
            if value.shape[axis] == length:
                continue
            if (mode == "bicubic" and not align_corners and dtype == "float32"
                    and img.placement_backend == 0):
                indices, weights, precision = _bicubic_aa_float_weights(value.shape[axis], length)
            else:
                indices, weights, precision = _antialias_weights(
                    value.shape[axis],
                    length,
                    mode,
                    integer,
                    "float64" if dtype == "float64" else "float32",
                    align_corners,
                )
            positions = jt.array(indices).stop_grad()
            coefficients = (
                jt.array(weights, dtype="float64") if dtype == "float64" else jt.array(weights)
            ).stop_grad()
            taps = indices.shape[1]
            shape = list(value.shape) + [taps]
            shape[axis] = length
            mapping = ["i0", "i1", "i2", "i3"]
            mapping[axis] = "@e0(i%d,i4)" % axis
            samples = (value.int32() if integer else value).reindex(
                shape, mapping, extras=[positions]
            )
            weight_shape = [1, 1, 1, 1, taps]
            weight_shape[axis] = length
            value = (samples * coefficients.reshape(weight_shape)).sum(4)
            if integer:
                # Fixed-point uint8 filtering rounds and saturates each axis.
                value = (
                    jt.right_shift(value + (1 << (precision - 1)), precision).clamp(0, 255).uint8()
                )
        return value if integer else value.cast(dtype)


# TODO: tf_mode to another function
def resize(img, size, mode="nearest", align_corners=False, tf_mode=False, antialias=False):
    if img.dim() != 4:
        raise ValueError("Input shape must be `(N, C, H, W)`!")
    n, c, h, w = img.shape
    H, W = size
    if h <= 0 or w <= 0 or H <= 0 or W <= 0:
        raise RuntimeError(
            f"Input and output sizes should be greater than 0, but got input "
            f"(H: {h}, W: {w}) output (H: {H}, W: {W})"
        )
    if mode not in ("nearest", "bilinear", "bicubic", "area"):
        raise ValueError("unsupported interpolation mode: {}".format(mode))
    if antialias:
        if mode not in ("bilinear", "bicubic") or tf_mode:
            raise ValueError("antialias requires bilinear/bicubic resize without tf_mode")
        return _antialias_resize(img, (H, W), mode, align_corners)
    fast = try_dispatch("nn.resize", img, (H, W), mode, align_corners, tf_mode)
    if fast is not None:
        return fast
    # A channels-last input is sampled from its NHWC storage and answered in
    # it; the indices are then laid out [N, H, W, C] for the same reason.
    source = None
    if mode in ("nearest", "bilinear", "bicubic") and records_no_grad(img):
        source = channels_last_source(img)
    if mode == "nearest" and not align_corners:
        # Index expressions, not index tensors: `floor(i * h / H)` is the
        # integer quotient. Tensors held here are what an auto-flush inside
        # this call computes in full -- four int32/float maps of the output's
        # size, 1 GB at an SD1.5 VAE's last upsample -- instead of fusing them.
        if source is None:
            return img.reindex([n, c, H, W], ["i0", "i1", f"i2*{h}/{H}", f"i3*{w}/{W}"])
        return channels_last_view(
            source.reindex([n, H, W, c], ["i0", f"i1*{h}/{H}", f"i2*{w}/{W}", "i3"])
        )
    if source is None:
        nid, cid, hid, wid = jt.index((n, c, H, W))
    else:
        nid, hid, wid, cid = jt.index((n, H, W, c))
    # The sampling coordinates come from an int32 `jt.index` scaled by a Python
    # float, and int32 * float promotes to float32 whatever the image is. So a
    # float64 image was resampled with float32 weights: the reference test
    # `interpolate_bilinear [cpu/float64]` came back accurate to 1.7e-7 --
    # single-precision epsilon -- where it is checked at 1e-7. Doing the
    # coordinate arithmetic in the image's own floating type fixes that, and
    # leaves every narrower dtype where it was: float16 and bfloat16 want
    # float32 coordinates, which is what torch computes them in too.
    if img.dtype == "float64":
        hid, wid = hid.float64(), wid.float64()
    # Scale by the integer ratio rather than by a precomputed Python float.
    # `hid * (h / H)` rounds `h / H` first and then multiplies, so the error is
    # whatever that one division lost, scaled up by the index -- and the Python
    # float is materialised as a float32 constant, so for a float64 image the
    # rounding is a float32 rounding: 2/3 reached the kernel as 0.66666669.
    # `hid * h / H` multiplies exactly (h and H are small integers) and rounds
    # once, at the end. Same expression, and it is the order the reference
    # implementations use.
    if align_corners:
        x = hid * (h - 1) / max(1, H - 1)
        y = wid * (w - 1) / max(1, W - 1)
    elif mode == "bicubic":
        x = (hid + 0.5) * h / H - 0.5
        y = (wid + 0.5) * w / W - 0.5
    elif mode == "nearest":
        x = hid * h / H
        y = wid * w / W
    elif mode == "area":
        """
        Area interpolation uses AdaptivePool2D to resize origin images.
        """
        stride = (h // H, w // W)
        assert stride[0] > 0 and stride[1] > 0
        x, y = jt.meshgrid(jt.arange(0, H, 1), jt.arange(0, W, 1))
        startH = jt.floor(x * h / H).int32()
        endH = jt.ceil((x + 1) * h / H).int32()
        maxH = int(jt.max(endH - startH).data)
        startW = jt.floor(y * w / W).int32()
        endW = jt.ceil((y + 1) * w / W).int32()
        maxW = int(jt.max(endW - startW).data)
        pixel_count = (endH - startH) * (endW - startW)
        adaptive_output = img.reindex(
            [img.shape[0], img.shape[1], H, W, maxH, maxW],
            ["i0", "i1", "@e0(i2, i3) + i4", "@e2(i2, i3) + i5"],
            extras=[startH, endH, startW, endW],
            overflow_conditions=[
                "i4 >= @e1(i2, i3) - @e0(i2, i3)",
                "i5 >= @e3(i2, i3) - @e2(i2, i3)",
            ],
            overflow_value=0,
        )
        return adaptive_output.reduce("sum", [4, 5]) / pixel_count[None, None, ...]
    else:
        if tf_mode:
            x = hid * h / H
            if H > h:
                x = x.clamp(0, h - 1)
            y = wid * w / W
            if W > w:
                y = y.clamp(0, w - 1)
        else:
            # `(hid + 0.5) * h / H - 0.5`, not `hid * (h/H) + (h/H*0.5 - 0.5)`:
            # algebraically the same, one rounding instead of three, and the
            # same order as the reference.
            x = (hid + 0.5) * h / H - 0.5
            if H > h:
                x = x.clamp(0, h - 1)
            y = (wid + 0.5) * w / W - 0.5
            if W > w:
                y = y.clamp(0, w - 1)
    if source is not None:
        return channels_last_view(_interpolate(_ChannelsLast(source), x, y, (nid, cid), mode))
    return _interpolate(img, x, y, (nid, cid), mode)


def interpolate(
    X,
    size=None,
    scale_factor=None,
    mode="bilinear",
    align_corners=False,
    tf_mode=False,
    antialias=False,
):
    if scale_factor is not None:
        size = [int(X.shape[-2] * scale_factor), int(X.shape[-1] * scale_factor)]
    if isinstance(size, int):
        size = (size, size)
    if scale_factor is not None and scale_factor > 1 and not antialias:
        return jt.nn.upsample(X, size, mode, align_corners, tf_mode)
    return jt.nn.resize(X, size, mode, align_corners, tf_mode, antialias=antialias)


__all__ = ["_bicubic", "_interpolate", "interpolate", "resize"]
