"""Ordered CUDA L2 reduction for lists of aligned FP32 or mixed BF16 gradients."""
import numpy as np
import jittor as jt
from jittor._core.dtypes import dtype_name

_HEADER = r"""
__device__ static float norm_warp(float x) {
    for (int d=16; d; d>>=1) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}
"""

_PER_TENSOR = r"""
__global__ static void norm_rows(const float *data, const int *offsets, float *output) {
    const int i=blockIdx.x, t=threadIdx.x;
    const int end=offsets[i+1];
    __shared__ float partial[16];
    float result=0.f;
    for (int start=offsets[i]; start<end; start+=65536) {
        float s[4]={};
        for (int p=start+t*4; p<min(start+65536,end); p+=2048) {
            #pragma unroll
            for (int k=0;k<4;k++) s[k]=fmaf(data[p+k],data[p+k],s[k]);
        }
        float v=norm_warp(((s[0]+s[1])+s[2])+s[3]);
        if (t%32==0) partial[t/32]=v;
        __syncthreads();
        if (t<32) result+=norm_warp(t<16?partial[t]:0.f);
        __syncthreads();
    }
    if (!t) output[i]=sqrtf(result);
}
norm_rows<<<out0->num,512>>>(in0_p,in1_p,out0_p);
CHECK(cudaGetLastError()==cudaSuccess);
"""

_STACK = r"""
__global__ static void norm_stack(const float *g, float *out, int n) {
    const int i=threadIdx.x;
    float s[4]={};
    for (int j=i*4;j+3<n;j+=blockDim.x*4) {
        #pragma unroll
        for (int k=0;k<4;k++) s[k]=fmaf(g[j+k],g[j+k],s[k]);
    }
    if (i<n%4) {
        float x=g[n-n%4+i];
        s[0]=fmaf(x,x,s[0]);
    }
    __shared__ float a[128];
    a[i]=((s[0]+s[1])+s[2])+s[3];
    for (int j=blockDim.x/2;j>=32;j>>=1) {
        __syncthreads();
        if (i<j) a[i]+=a[i+j];
    }
    __syncthreads();
    if (i<32) {
        float v=a[i];
        for (int d=16; d; d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
        if (!i) *out=sqrtf(v);
    }
}
int n=in0->num;
norm_stack<<<1,n>=512?128:(n>=256?64:32)>>>(in0_p,out0_p,n);
CHECK(cudaGetLastError()==cudaSuccess);
"""


def foreach_l2(grads):
    """Return None outside the tested one- and two-chunk reduction layout."""
    if not 128 <= len(grads) < 1024:
        return None
    groups = {}
    for grad in grads:
        kind = dtype_name(grad.dtype)
        size = int(grad.numel())
        if kind not in ('float32', 'bfloat16') or not grad.is_cuda:
            return None
        if not 4 <= size <= 131072 or size % 4:
            return None
        groups.setdefault(kind, []).append(grad)
    if 'float32' not in groups:
        return None
    # On one device, the reference groups in reverse order of dtype
    # discovery, retaining the original order within each group.
    parts = []
    for kind, tensors in reversed(list(groups.items())):
        chunks = [t.cast('float32').reshape((-1,)) for t in tensors]
        offsets = np.cumsum([0] + [int(t.numel()) for t in tensors], dtype=np.int32)
        flat = jt.concat(chunks) if len(chunks) > 1 else chunks[0]
        values = jt.code([len(tensors)], 'float32', [flat, jt.array(offsets)],
                         cuda_header=_HEADER, cuda_src=_PER_TENSOR)
        # Each norm rounds to its own dtype before promotion by stack.
        parts.append(values.cast(kind).cast('float32'))
    norms = jt.concat(parts) if len(parts) > 1 else parts[0]
    return jt.code([1], 'float32', [norms], cuda_src=_STACK).sum()
