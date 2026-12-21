"""CUDA row log-sum-exp with a fixed summation order and analytic VJP."""
import jittor as jt
from jittor._runtime.dispatch import optional_kernel


# Each thread accumulates four independent lanes. The warp and block
# reductions below use a fixed order and never accumulate through atomics.
_SUM = r"""
__global__ static void sum_rows(const float* data, float* out, int width) {
    constexpr int threads = 512;
    __shared__ float partial[threads / 32];
    int tid = threadIdx.x;
    const float* row = data + blockIdx.x * width;
    float lane[4] = {};
    for (int i = tid * 4; i < width; i += threads * 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) lane[j] += row[i + j];
    }
    float acc = lane[0] + lane[1] + lane[2] + lane[3];
    for (int skip = 16; skip; skip >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, skip);
    if ((tid & 31) == 0) partial[tid >> 5] = acc;
    __syncthreads();
    for (int stride = threads / 64; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (!tid) out[blockIdx.x] = partial[0];
}
sum_rows<<<in0_shape0, 512>>>(in0_p, out0_p, in0_shape1);
CHECK(cudaGetLastError() == cudaSuccess);
"""


class _LogSumExpRows(jt.Function):
    def execute(self, x):
        self.original = x
        with jt.flag_scope(amp_reg=0):
            maximum = x.max(1, keepdims=True)
            shift = jt.ternary(jt.isinf(maximum), jt.zeros_like(maximum), maximum)
            values = jt.exp(x - shift).contiguous()
            total = jt.code([x.shape[0], 1], "float32", [values], cuda_src=_SUM)
            return shift + jt.log(total)

    def grad(self, dy):
        if dy is None:
            return None
        # Rebuild from the original input to preserve second derivatives.
        x = self.original
        with jt.flag_scope(amp_reg=0):
            return dy * jt.exp(x - _LogSumExpRows.apply(x))


def _supports(x):
    if (not jt.flags.use_cuda or int(x.placement_backend) not in (-1, 1)
            or x.ndim != 2 or not x._storage_is_contiguous()):
        return False
    rows, width = map(int, x.shape)
    return (rows > 0 and 2048 <= width < 2**30 and width % 4 == 0
            and rows * width < 2**31)


@optional_kernel("math.logsumexp_rows", "cuda", dtypes=("float32",), supports=_supports)
def logsumexp_rows(x):
    return _LogSumExpRows.apply(x)


# For a small number of contiguous rows, halve the block before reducing
# within a warp. Reducing each warp first changes the FP32 addition order.
_SHORT_SUM = r"""
__global__ static void short_sum(const float* x, float* out, int width) {
    const int tid = threadIdx.x;
    const float* row = x + blockIdx.x * width;
    float lane[4] = {};
    for (int i = tid * 4; i < width; i += blockDim.x * 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) lane[j] += row[i + j];
    }
    __shared__ float partial[256];
    partial[tid] = lane[0] + lane[1] + lane[2] + lane[3];
    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid < 32) {
        float acc = partial[tid];
        for (int stride = 16; stride; stride >>= 1)
            acc += __shfl_down_sync(0xffffffff, acc, stride);
        if (tid == 0) out[blockIdx.x] = acc;
    }
}
int threads = 32;
while (threads < 256 && threads * 8 <= in0_shape1) threads *= 2;
short_sum<<<in0_shape0, threads>>>(in0_p, out0_p, in0_shape1);
CHECK(cudaGetLastError() == cudaSuccess);
"""


class _ShortSum(jt.Function):
    def execute(self, x):
        self.shape = tuple(x.shape)
        return jt.code([x.shape[0], 1], "float32", [x], cuda_src=_SHORT_SUM)

    def grad(self, dy):
        return None if dy is None else dy.expand(self.shape)


def _short_rows_supported(x):
    if (not jt.flags.use_cuda or int(x.placement_backend) not in (-1, 1)
            or x.ndim != 2 or not x._storage_is_contiguous()):
        return False
    rows, width = map(int, x.shape)
    return 0 < rows <= 2 and 128 <= width <= 2048 and width % 4 == 0


@optional_kernel("math.short_row_sum", "cuda", dtypes=("float32",), supports=_short_rows_supported)
def short_row_sum(x):
    with jt.flag_scope(amp_reg=0):
        return _ShortSum.apply(x)
