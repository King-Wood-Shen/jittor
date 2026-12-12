"""Deterministic FP32 row statistics for large CUDA cross entropy."""
import jittor as jt


_ROW_STATS_HEADER = r'''
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
template<bool maximum>
__device__ __forceinline__ float ce_fold(float value, float* shared) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int distance = 16; distance; distance >>= 1) {
        float other = __shfl_down_sync(0xffffffff, value, distance);
        value = maximum ? fmaxf(value, other) : __fadd_rn(value, other);
    }
    __syncthreads();
    if (!lane) shared[warp] = value;
    __syncthreads();
    value = threadIdx.x < 32 ? shared[lane] : (maximum ? -INFINITY : 0.f);
    if (!warp) {
        for (int distance = 16; distance; distance >>= 1) {
            float other = __shfl_down_sync(0xffffffff, value, distance);
            value = maximum ? fmaxf(value, other) : __fadd_rn(value, other);
        }
    }
    if (!threadIdx.x) shared[0] = value;
    __syncthreads();
    return shared[0];
}

__global__ static void ce_row_stats(const float* input, float* shift,
                            float* log_partition, int classes) {
    __shared__ float shared[32];
    const float* row = input + int64_t(blockIdx.x) * classes;
    const int vector_end = classes - classes % (4 * 1024);
    float top = -INFINITY;
    for (int base = int(threadIdx.x) * 4; base < vector_end; base += 4 * 1024)
        for (int j = 0; j < 4; ++j) top = fmaxf(top, row[base + j]);
    for (int col = vector_end + threadIdx.x; col < classes; col += 1024)
        top = fmaxf(top, row[col]);
    top = ce_fold<true>(top, shared);
    float total = 0.f;
    for (int base = int(threadIdx.x) * 4; base < vector_end; base += 4 * 1024)
        for (int j = 0; j < 4; ++j)
            total = __fadd_rn(total, expf(__fsub_rn(row[base + j], top)));
    for (int col = vector_end + threadIdx.x; col < classes; col += 1024)
        total = __fadd_rn(total, expf(__fsub_rn(row[col], top)));
    total = ce_fold<false>(total, shared);
    if (!threadIdx.x) {
        shift[blockIdx.x] = top;
        log_partition[blockIdx.x] = logf(total);
    }
}
'''


class _CrossEntropyRowStats(jt.Function):
    """Internal fixed shift plus log-partition, with a differentiable VJP.

    The shift is a numerical constant for AD. Differentiating the centered
    partition supplies softmax, so both CE and its higher derivatives retain
    their original mathematical formula without differentiating argmax.
    """

    def execute(self, x):
        self.original_input = x
        with jt.flag_scope(amp_reg=0):
            return jt.code([(x.shape[0],), (x.shape[0],)],
                           ['float32', 'float32'], [x.contiguous()],
                           cuda_header=_ROW_STATS_HEADER,
                           cuda_src=r'''const int rows = in0->shape[0];
const int classes = in0->shape[1];
ce_row_stats<<<rows, 1024>>>(in0_p, out0_p, out1_p, classes);
CHECK(cudaGetLastError() == cudaSuccess);
''')

    def grad(self, grad_shift, grad_partition):
        if grad_partition is None:
            return None
        x = self.original_input
        with jt.flag_scope(amp_reg=0):
            shift, partition = _CrossEntropyRowStats.apply(x)
            probability = ((x - shift.broadcast(x, [1]))
                           - partition.broadcast(x, [1])).exp()
            return probability * grad_partition.broadcast(x, [1])


def row_statistics(x):
    """Return per-row shift and centered log-partition for admitted FP32 input."""
    return _CrossEntropyRowStats.apply(x)


class _CrossEntropyGradient(jt.Function):
    """Native target FMA order, with a differentiable probability/scale VJP."""

    def execute(self, probability, scale, safe_target):
        self.probability = probability
        self.scale = scale
        self.safe_target = safe_target
        with jt.flag_scope(amp_reg=0):
            return jt.code(probability.shape, 'float32',
                           [probability.contiguous(), scale.contiguous(),
                            safe_target.int64().contiguous()], cuda_src=r"""
__global__ static void ce_gradient_combine(@ARGS_DEF) {
    @PRECALC
    const int64_t size = int64_t(in0_shape0) * in0_shape1;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t row = i / in0_shape1;
        const float p = in0_p[i], s = in1_p[row];
        out0_p[i] = i % in0_shape1 == in2_p[row]
            ? fmaf(p, s, -s) : __fmul_rn(p, s);
    }
}
const int64_t size = int64_t(in0->shape[0]) * in0->shape[1];
const int blocks = int((size + 255) / 256 < 4096 ? (size + 255) / 256 : 4096);
ce_gradient_combine<<<blocks, 256>>>(@ARGS);
CHECK(cudaGetLastError() == cudaSuccess);
""")

    def grad(self, gradient):
        # Retain the original graph for mixed second derivatives. In
        # particular, never detach probability to reproduce a first VJP.
        probability, scale, target = self.probability, self.scale, self.safe_target
        with jt.flag_scope(amp_reg=0):
            dp = gradient * scale.broadcast(probability, [1])
            picked = gradient.reindex([probability.shape[0]],
                                      ['i0', '@e0(i0)'], extras=[target])
            ds = (gradient * probability).sum([1]) - picked
        return dp, ds, None


def combine_gradient(probability, scale, safe_target):
    """Combine large-row FP32 CE gradients in the native FMA order."""
    return _CrossEntropyGradient.apply(probability, scale, safe_target)
