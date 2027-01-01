"""Ordered reduction for detached, contiguous FP32 vectors on CUDA."""
import jittor as jt

_HEADER = r"""
__device__ __forceinline__ float vector_tree_sum(float v) {
    __shared__ float buf[512];
    const int tid = threadIdx.x;
    buf[tid] = v;
    __syncthreads();
    for (int s = 256; s >= 32; s >>= 1) {
        if (tid < s) buf[tid] += buf[tid+s];
        __syncthreads();
    }
    v = buf[tid];
    for (int s = 16; s; s >>= 1)
        v += __shfl_down_sync(0xffffffff, v, s);
    return v;
}

__global__ void vector_mean_part(const float* x, float* partial, int n) {
    float a=0, b=0, c=0, d=0;
    for (int i=4*(blockIdx.x*512+threadIdx.x); i<n; i+=4*512*gridDim.x) {
        a+=x[i]; b+=x[i+1]; c+=x[i+2]; d+=x[i+3];
    }
    const float sum = vector_tree_sum(((a+b)+c)+d);
    if (!threadIdx.x) partial[blockIdx.x] = sum;
}

__global__ void vector_mean_final(const float* partial, float* out, int count, int n) {
    const float sum = vector_tree_sum(threadIdx.x < count ? partial[threadIdx.x] : 0.f);
    if (!threadIdx.x) out[0] = sum * __fdiv_rn(1.f, float(n));
}
"""


def vector_mean(x):
    n = int(x.shape[0])
    # One block for short vectors, otherwise target 16 values per thread.
    # Keep the final reduction within one block.
    blocks = (n + 8191) // 8192 if n >= 512 * 256 else 1
    assert 0 < n <= 512 * 8192 and n % 4 == 0
    partial = jt.code([blocks], x.dtype, [x], cuda_header=_HEADER,
                      cuda_src=f"vector_mean_part<<<{blocks},512>>>(in0_p,out0_p,{n});")
    value = jt.code([1], x.dtype, [partial], cuda_header=_HEADER,
                    cuda_src=f"vector_mean_final<<<1,512>>>(in0_p,out0_p,{blocks},{n});")
    return value.reshape(())
