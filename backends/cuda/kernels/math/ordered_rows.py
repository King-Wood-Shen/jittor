"""Opt-in CUDA inference reductions for contiguous float32 tensors."""

import jittor as jt


# The four independent sums are folded before the warp shuffle. For long
# rows the second reduction combines warp totals in shared memory.
_KERNELS = r"""
__global__ void ordered_row_sum_f32(const float* x, float* sums, int width) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    float v[4]={};
    for (int col=threadIdx.x*4;col<width;col+=blockDim.x*4)
        for (int j=0;j<4;j++) v[j]+=x[blockIdx.x*width+col+j];
    float s=((v[0]+v[1])+v[2])+v[3];
    for (int offset=16;offset;offset/=2)
        s+=__shfl_down_sync(0xffffffff,s,offset);
    __shared__ float partial[16];
    if (lane==0) partial[warp]=s;
    __syncthreads();
    for (int stride=blockDim.x/64;stride;stride/=2) {
        if (threadIdx.x<stride) partial[threadIdx.x]+=partial[threadIdx.x+stride];
        __syncthreads();
    }
    if (!threadIdx.x) sums[blockIdx.x]=partial[0];
}

__global__ void ordered_scan_f32(const float* sums,float* out,int n) {
    int lane=threadIdx.x;
    int start=15*lane;
    float s=0;
    for (int i=start;i<start+15 && i<n;i++) s+=sums[i];
    for (int stride=1;stride<32;stride*=2) {
        float t=__shfl_up_sync(0xffffffff,s,stride);
        if (lane>=stride) s+=t;
    }
    float prefix=__shfl_up_sync(0xffffffff,s,1);
    if (!lane) prefix=0;
    for (int i=start;i<start+15 && i<n;i++) out[i]=(prefix+=sums[i]);
}
"""


def sum_last_pair(x):
    """Reduce a contiguous pair of trailing axes, retaining both axes."""
    rows = int(x.shape[0]) * int(x.shape[1])
    width = int(x.shape[2]) * int(x.shape[3])
    if not 1 <= rows <= 480 or width not in (1024, 8192):
        return None
    threads = 512 if width == 8192 else 32
    return jt.code([x.shape[0], x.shape[1], 1, 1], "float32", [x],
                   cuda_header=_KERNELS,
                   cuda_src=f"ordered_row_sum_f32<<<{rows},{threads}>>>(in0_p,out0_p,{width});")


def scan_vector(x):
    """Inclusive scan of a single vector in one warp of 15-value segments."""
    size = int(x.shape[1])
    if not 1 <= size <= 32 * 15:
        return None
    return jt.code(list(x.shape), "float32", [x], cuda_header=_KERNELS,
                   cuda_src=f"ordered_scan_f32<<<1,32>>>(in0_p,out0_p,{size});")


def mean_last_axis(x):
    """Use a single warp and four accumulators per lane for aligned rows."""
    width = int(x.shape[-1])
    rows = int(x.shape[0]) * int(x.shape[1])
    if width < 128 or width > 2048 or width % 128 or not 1 <= rows <= 65535:
        return None
    total = jt.code([x.shape[0], x.shape[1], 1], "float32", [x],
                    cuda_header=_KERNELS,
                    cuda_src=f"ordered_row_sum_f32<<<{rows},32>>>(in0_p,out0_p,{width});")
    return total * (1.0 / width)


def mean_transposed_rows(packed):
    """Reduce packed rows using the source matrix's strided reduction order."""
    batch, length, width = packed.shape
    return jt.code([batch, length, 1], "float32", [packed], cuda_src=r"""
__global__ void strided_mean(const float* x, float* y, int length, int width) {
    int lane = threadIdx.x % 16;
    int row = blockIdx.x * 8 + threadIdx.x / 16;
    float v[4] = {};
    if (row < length) {
        for (int col = lane; col < width; col += 64) {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                v[j] = __fadd_rn(v[j], x[row * width + col + j * 16]);
        }
    }
    float s = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[1]), v[2]), v[3]);
    for (int step = 8; step > 0; step >>= 1)
        s += __shfl_down_sync(0xffffffff, s, step, 16);
    if (lane == 0 && row < length) y[row] = s * __fdiv_rn(1.f, float(width));
}
int length = in0->shape[1];
strided_mean<<<(length + 7) / 8, 128>>>(in0_p, out0_p, length, in0->shape[2]);
CHECK(0 == cudaGetLastError());
""")
