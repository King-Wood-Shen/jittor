"""Ordered FP32 summation over the middle axis of dense sequence tensors."""

import jittor as jt


class SequenceSum(jt.Function):
    def execute(self, x):
        batch, length, width = self.input_shape = tuple(x.shape)
        return jt.code([batch, width], "float32", [x], cuda_src=r"""
__global__ void sequence_sum(const float* x, float* y, int rows, int length, int width) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(rows) * width) return;
    int64_t base = i / width * length * width + i % width;
    float sums[4] = {};
    for (int j = 0; j < length; ++j)
        sums[j % 4] = __fadd_rn(sums[j % 4], x[base + int64_t(j) * width]);
    y[i] = __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]), sums[3]);
}
sequence_sum<<<(out0->numel()+255)/256,256>>>(
    in0_p, out0_p, in0->shape[0], in0->shape[1], in0->shape[2]);
CHECK(0 == cudaGetLastError());
""")

    def grad(self, g):
        batch, _, width = self.input_shape
        return g.reshape((batch, 1, width)).broadcast(self.input_shape)
