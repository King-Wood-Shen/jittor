"""Bilinear inference on dense NHWC storage with FP32 coordinate arithmetic."""
import jittor as jt
from jittor._runtime.dispatch import optional_kernel
from jittor.nn.functional._layout import channels_last_source, channels_last_view, records_no_grad

_SOURCE = r"""
__global__ static void resize_bf16_nhwc(@ARGS_DEF) {
    @PRECALC
    int h = in0_shape1, w = in0_shape2, c = in0_shape3;
    int oh = out0_shape1, ow = out0_shape2, total = out0_shape0 * oh * ow * c;
    const auto *src = in0_p;
    auto *dst = out0_p;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int pixel = idx / c;
    int x = pixel % ow, y = (pixel / ow) % oh, n = pixel / ow / oh;
    float sy = fmaxf(0.f, __fmaf_rn(__fdiv_rn(float(h),float(oh)), y + 0.5f, -0.5f));
    float sx = fmaxf(0.f, __fmaf_rn(__fdiv_rn(float(w),float(ow)), x + 0.5f, -0.5f));
    int y0 = min(int(sy), h-1), x0 = min(int(sx), w-1);
    int y1 = min(y0+1,h-1), x1 = min(x0+1,w-1);
    float dy = sy-y0, dx = sx-x0;
    int offset = idx % c;
    float a = float(src[((n*h+y0)*w+x0)*c+offset]);
    float b = float(src[((n*h+y0)*w+x1)*c+offset]);
    float d = float(src[((n*h+y1)*w+x0)*c+offset]);
    float e = float(src[((n*h+y1)*w+x1)*c+offset]);
    float top = __fmaf_rn(1.f-dx, a, __fmul_rn(dx,b));
    float bot = __fmaf_rn(1.f-dx, d, __fmul_rn(dx,e));
    dst[idx] = out0_type(__fmaf_rn(1.f-dy, top, __fmul_rn(dy,bot)));
}
int count = out0->num;
resize_bf16_nhwc<<<1 + (count - 1) / 256, 256>>>(@ARGS);
CHECK(cudaGetLastError() == cudaSuccess);
"""


def _supports(img, size, mode, align_corners, tf_mode):
    if (mode != "bilinear" or align_corners or tf_mode or not records_no_grad(img)
            or not jt.flags.use_cuda or int(img.placement_backend) not in (-1, 1)
            or channels_last_source(img) is None):
        return False
    n, c, h, w = map(int, img.shape)
    oh, ow = map(int, size)
    return (0 < n * c * max(h * w, oh * ow) < 2**31
            and max(h, w, oh, ow) < 2**23 and (h, w) != (oh, ow))


@optional_kernel("nn.bilinear_channels_last", "cuda", dtypes=("bfloat16",), supports=_supports)
def _bilinear_cuda(img, size, mode, align_corners, tf_mode):
    n, c = img.shape[:2]
    with jt.flag_scope(amp_reg=0):
        y = jt.code([n, size[0], size[1], c], "bfloat16",
                    [channels_last_source(img)], cuda_src=_SOURCE)
        return channels_last_view(y)
