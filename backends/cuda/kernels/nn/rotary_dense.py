"""FP32 split-half rotary inference for dense CUDA sequences."""

import jittor as jt


def rotate_dense(x, cos, sin):
    # The sine term is rounded first. The final multiply-add rounds once.
    return jt.code(x.shape, "float32", [x, cos, sin], cuda_src=r"""
__global__ void rotate_dense(const float* x, const float* c, const float* s,
                             float* y, int64_t n, int seq, int heads, int width) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int h = width / 2;
    int col = i % width;
    int64_t t = ((i / width / heads) % seq) * h + col % h;
    float paired = col < h ? -x[i+h] : x[i-h];
    y[i] = __fmaf_rn(x[i], c[t], __fmul_rn(paired, s[t]));
}
int64_t n = in0->numel();
if (n) {
    rotate_dense<<<(n+255)/256, 256>>>(in0_p, in1_p, in2_p, out0_p, n,
        in0->shape[1], in0->shape[2], in0->shape[3]);
    CHECK(0 == cudaGetLastError());
}
""")
