"""Single-tile masked BF16 attention on CUDA, with explicit FP32 accumulators."""
import jittor as jt
from jittor._core.dtypes import dtype_name

_HEADER = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
namespace masked128 {
using T=__nv_bfloat16;
__device__ float reduce(float x,bool maximum) {
    for(int i=16;i;i>>=1){
        float y=__shfl_xor_sync(0xffffffff,x,i);
        x=maximum?fmaxf(x,y):x+y;
    }
    return x;
}
__device__ unsigned packed_pair(T a,T b) {
    return unsigned(__bfloat16_as_ushort(a))|(unsigned(__bfloat16_as_ushort(b))<<16);
}

__global__ void tile_forward(const float *scores,const unsigned char *mask,
                             const T *v,T *y,float *lse,int m,int n) {
    int row=blockIdx.x,lane=threadIdx.x,sub=lane%4,col=lane/4;
    float top=-INFINITY,denom=0,acc[16][4]={};
    {
        constexpr int Width=128;
        constexpr int start=0;
        float xs[Width/4],peak=top;
        for(int j=0;j<Width/4;j++){
            int k=start+sub*2+(j/2)*8+j%2;
            xs[j]=(k<n&&mask[row*n+k])?__fmul_rn(scores[row*n+k],0.08838834764831845f):-INFINITY;
            peak=fmaxf(peak,xs[j]);
        }
        peak=reduce(peak,true);
        if(peak==-INFINITY){
            if(!lane)lse[row]=0;
            for(int i=lane;i<128;i+=32)y[row*128+i]=T(0.f);
            return;
        }

        top=peak;
        T p[Width/4];

        for(int half=0;half<Width/32;half++){
            float local=0;
            for(int j=8*half;j<8*(half+1);j++){
                constexpr float log2e=1.4426950408889634f;
                // Scale both operands before subtraction, avoiding contraction.
                float e=__fmul_rn(xs[j],log2e)-__fmul_rn(top,log2e);
                float z=exp2f(e);
                local+=z;
                p[j]=T(z);
            }
            local+=__shfl_xor_sync(0xffffffff,local,1);
            local+=__shfl_xor_sync(0xffffffff,local,2);
            denom+=local;
        }

        for(int c=0;c<16;c++){
            float *a=acc[c];

            for(int t=0;t<Width/16;t++){
                unsigned pa=packed_pair(p[t*4],p[t*4+1]),pb=packed_pair(p[t*4+2],p[t*4+3]);
                T vals[4];
                for(int j=0;j<4;j++){
                    int k=start+t*16+2*sub+8*(j/2)+j%2;
                    vals[j]=k<n?v[((row/m)*n+k)*128+c*8+col]:T(0.f);
                }
                unsigned va=packed_pair(vals[0],vals[1]),vb=packed_pair(vals[2],vals[3]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
                  : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]) : "r"(pa),"r"(pb),"r"(va),"r"(vb));
            }
        }
    }
    if(!lane){
        constexpr float factor=1.4426950408889634f;
        float mx=__fmul_rn(top,factor);
        lse[row]=__fdiv_rn(mx,factor)+logf(denom);
    }
    if(col==0)for(int c=0;c<16;c++)for(int j=0;j<2;j++)
        y[row*128+c*8+2*sub+j]=T(denom==0?0.f:acc[c][j]*(1.f/denom));
}



template<int lanes> __global__ void grad(const float *scores,const unsigned char *mask,const float *dp,
 const T *dy,const T *y,const float *lse,T *p,T *ds,int n) {
 int row=blockIdx.x,lane=threadIdx.x;
 float dot=0;
 if(lane<lanes) for(int j=8*lane;j<128;j+=lanes*8)
  for(int l=0;l<8;l++)dot+=float(dy[row*128+j+l])*float(y[row*128+j+l]);
 for(int j=1;j<lanes;j*=2)dot+=__shfl_xor_sync(0xffffffff,dot,j);
 dot=__shfl_sync(0xffffffff,dot,0);
 for(int j=lane;j<n;j+=32){
  int idx=row*n+j;
  constexpr float scale=0.08838834764831845f;
  float x=__fmul_rn(scores[idx],scale)-lse[row];
  float prob=mask[idx]?expf(x):0.f;
  p[idx]=T(prob);
  ds[idx]=T(float(p[idx])*(dp[idx]-dot)*scale);
 }
}
}
"""

# Input matrices are contiguous. cuBLAS sees the transposed row-major layouts.
_MM = r"""
#include <cublas_v2.h>
static cublasHandle_t masked128_blas() {
    static thread_local cublasHandle_t handle = nullptr;
    if (!handle) ASSERT(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS);
    return handle;
}
"""


def _mm(x, y, transpose_left=False, transpose_right=False, fp32=False):
    b, m, k = map(int, x.shape)
    if transpose_left:
        m, k = k, m
    _, r, n = map(int, y.shape)
    if transpose_right:
        r, n = n, r
    assert k == r and b == y.shape[0]
    a, c = ('CUBLAS_OP_T' if t else 'CUBLAS_OP_N' for t in (transpose_left, transpose_right))
    return jt.code((b, m, n), 'float32' if fp32 else 'bfloat16', [x, y], cuda_header=_MM,
                   cuda_src=f"""
        float alpha=1, beta=0;
        auto status=cublasGemmStridedBatchedEx(masked128_blas(),{c},{a},
            {n},{m},{k},&alpha,in1_p,CUDA_R_16BF,{n if not transpose_right else k},{n*k},
            in0_p,CUDA_R_16BF,{m if transpose_left else k},{m*k},&beta,
            out0_p,{'CUDA_R_32F' if fp32 else 'CUDA_R_16BF'},{n},{m*n},{b},
            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
        ASSERT(status==CUBLAS_STATUS_SUCCESS);
    """)


def _pad(x, reverse=False):
    b, n, d = x.shape
    if n < 128:
        x = jt.concat([x, jt.zeros((b, 128-n, d), dtype='bfloat16')], dim=1)
    if reverse:
        x = jt.concat([x[:, 64:], x[:, :64]], dim=1)
    return x.contiguous()


class _Attention(jt.Function):
    def execute(self, q, k, v, mask):
        b, n, _ = q.shape
        scores = _mm(q, k, transpose_right=True, fp32=True)
        y, lse = jt.code([q.shape, (b, n)], ['bfloat16', 'float32'], [scores, mask, v],
                         cuda_header=_HEADER, cuda_src=f"""
            masked128::tile_forward<<<{b*n},32>>>(in0_p,(const unsigned char*)in1_p,
                (const masked128::T*)in2_p,(masked128::T*)out0_p,out1_p,{n},{n});
        """)
        self.saved = q, k, v, mask, scores, y, lse
        return y

    def grad(self, dy):
        q, k, v, mask, scores, y, lse = self.saved
        b, n, _ = q.shape
        dy = dy.contiguous()
        dp = _mm(dy, v, transpose_right=True, fp32=True)
        p, ds = jt.code([scores.shape, scores.shape], ['bfloat16', 'bfloat16'],
                        [scores, mask, dp, dy, y, lse], cuda_header=_HEADER, cuda_src=f"""
            masked128::grad<2><<<{b*n},32>>>(in0_p,(const unsigned char*)in1_p,in2_p,
                (const masked128::T*)in3_p,(const masked128::T*)in4_p,in5_p,
                (masked128::T*)out0_p,(masked128::T*)out1_p,{n});
        """)
        # dQ reduces keys from the last 64-column range to the first.
        dq = _mm(_pad(ds.transpose(0, 2, 1), True), _pad(k, True), transpose_left=True)
        dk = _mm(_pad(ds), _pad(q), transpose_left=True)
        dv = _mm(_pad(p), _pad(dy), transpose_left=True)
        return dq, dk, dv, None


def apply(q, k, v, mask):
    b, h, n, d = q.shape
    assert d == 128 and 64 < n <= 128 and b*h <= 128
    assert all(t.shape == q.shape and dtype_name(t.dtype)=='bfloat16' for t in (q,k,v))
    assert dtype_name(mask.dtype)=='bool' and tuple(mask.shape)==(b,1,n,n)
    flat = [t.contiguous().reshape((b*h,n,d)) for t in (q,k,v)]
    valid = mask.broadcast((b,h,n,n)).contiguous().reshape((b*h,n,n))
    return _Attention()(*flat, valid).reshape(q.shape)


class _SevenHeads(jt.Function):
    """Repeat KV heads and accumulate their adjoints in FP32 before casting."""
    def execute(self, x):
        b, h, n, d = x.shape
        self.shape = (b, h, 7, n, d)
        return x[:, :, None, :, :].broadcast(self.shape).contiguous().reshape((b, h*7, n, d))

    def grad(self, dy):
        with jt.flag_scope(amp_reg=0):
            groups = dy.reshape(self.shape)
            a, b, c, d, e, f, g = (groups[:, :, i].float32() for i in range(7))
            return ((((a + e) + (b + f)) + (c + g)) + d).bfloat16()


def grouped(q, k, v, mask):
    assert k.shape == v.shape and k.shape[1]*7 == q.shape[1]
    return apply(q, _SevenHeads()(k), _SevenHeads()(v), mask)
