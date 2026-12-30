"""CUDA softmax kernels owned by the neural-network backend domain."""

import jittor as jt
from jittor import nn
from jittor._core.dtypes import dtype_name
from functools import lru_cache
from jittor._runtime.backend_libraries import library_resource
from jittor._runtime.dispatch import dispatch_context, optional_kernel, select_kernel

def _supports_softmax(a, log=False, zero_all_neg_inf=False, dim=-1):
    if not a.shape:
        return False
    if dim != -1 and dim != len(a.shape)-1:
        return False
    if int(a.shape[-1]) <= 0:
        return False
    return True


def can_softmax_v1(a, dim):
    return select_kernel("nn.softmax", a, dim=dim) is not None


def _softmax_schedule(length):
    if length < 10000:
        return "register", (125 if length % 125 == 0 else 128)
    if length <= 16384:
        return "register", (500 if length % 500 == 0 else 512)
    if length <= 65536:
        return "register", (250 if length % 250 == 0 else 256)
    return "stream", 512


def _softmax_streaming_grad(x, grad_x, threads, log=False):
    return jt.code(
        x.shape,
        x.dtype,
        [x, grad_x],
        cuda_header=f'''
#include <{library_resource('cub', 'home')}cub/cub.cuh>
#include <type/fp16_compute.h>
''',
        cuda_src=f'''
__global__ void kernel(in0_type* x, in1_type* g, out0_type* dx, int len) {{
    typedef cub::BlockReduce<float, {threads}> BlockReduce;
    constexpr int need_log = {int(log)};
    __shared__ typename BlockReduce::TempStorage storage;
    __shared__ float row_sum;
    int base = blockIdx.x * len;

    float local = 0.0f;
    for (int col = threadIdx.x; col < len; col += blockDim.x)
        local += need_log
            ? float(g[base + col])
            : float(x[base + col]) * float(g[base + col]);
    float reduced = BlockReduce(storage).Sum(local);
    if (threadIdx.x == 0) row_sum = reduced;
    __syncthreads();

    for (int col = threadIdx.x; col < len; col += blockDim.x) {{
        float xv = float(x[base + col]);
        float gv = float(g[base + col]);
        dx[base + col] = need_log
            ? out0_type(gv - expf(xv) * row_sum)
            : out0_type(xv * (gv - row_sum));
    }}
}}
int len = in0->shape[in0->shape.size()-1];
int rows = in0->numel() / len;
if (rows) {{
    kernel<<<rows, {threads}>>>(in0_p, in1_p, out0_p, len);
    CHECK(0 == cudaGetLastError());
}}
''')


@lru_cache(maxsize=256)
def _short_softmax_source(length, log, zero_all_neg_inf):
    # One sub-warp owns one row. Keep all subtraction, exponentiation and
    # accumulation in FP32, and round only when storing the requested dtype.
    # The XOR tree has a fixed order independent of CUB's block algorithm.
    width = min(32, 1 << (length - 1).bit_length())
    slots = (1 << (length - 1).bit_length()) // width
    rows_per_block = 128 // width
    return f"""
__global__ void softmax_short(in0_type* x, out0_type* y, int64_t rows) {{
    constexpr int width = {width};
    constexpr int slots = {slots};
    constexpr int length = {length};
    constexpr int need_log = {int(log)};
    constexpr int zero_neg_inf = {int(zero_all_neg_inf)};
    int64_t row = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    int lane = threadIdx.x;
    unsigned mask = __activemask();
    float values[slots];
    #pragma unroll
    for (int i = 0; i < slots; ++i) {{
        int col = lane + i * width;
        values[i] = col < length ? float(x[row * length + col]) : -INFINITY;
    }}
    float maximum = values[0];
    int all_neg_inf = 1;
    #pragma unroll
    for (int i = 0; i < slots; ++i) {{
        maximum = maximum > values[i] ? maximum : values[i];
        // Padding is -Inf. NaN in any actual column prevents the explicit
        // all-masked policy from silently replacing the row with zeros.
        all_neg_inf &= values[i] == -INFINITY;
    }}
    #pragma unroll
    for (int offset = width / 2; offset > 0; offset /= 2) {{
        float other = __shfl_xor_sync(mask, maximum, offset, width);
        maximum = maximum < other ? other : maximum;
        all_neg_inf &= __shfl_xor_sync(mask, all_neg_inf, offset, width);
    }}
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < slots; ++i) {{
        float shifted = values[i] - maximum;
        if (need_log) {{
            values[i] = shifted;
            sum += expf(shifted);
        }} else {{
            values[i] = zero_neg_inf && all_neg_inf ? 0.0f : expf(shifted);
            sum += values[i];
        }}
    }}
    #pragma unroll
    for (int offset = width / 2; offset > 0; offset /= 2)
        sum += __shfl_xor_sync(mask, sum, offset, width);
    float normalizer = need_log ? logf(sum) : sum;
    #pragma unroll
    for (int i = 0; i < slots; ++i) {{
        int col = lane + i * width;
        if (col < length) {{
            float value = need_log ? values[i] - normalizer
                : (zero_neg_inf && all_neg_inf ? 0.0f : values[i] / normalizer);
            y[row * length + col] = out0_type(value);
        }}
    }}
}}
int64_t rows = in0->numel() / {length};
if (rows) {{
    softmax_short<<<(rows + {rows_per_block - 1}) / {rows_per_block},
                    dim3({width}, {rows_per_block})>>>(in0_p, out0_p, rows);
    CHECK(0 == cudaGetLastError());
}}
"""


def _short_softmax_forward(x, length, log, zero_all_neg_inf):
    result = jt.code(x.shape, x.dtype, [x], cuda_header="""
#include <cmath>
#include <type/fp16_compute.h>
""", cuda_src=_short_softmax_source(length, log, zero_all_neg_inf))
    # Device numeric_limits in the existing half-type header are constexpr.
    # This is a front-end option, independent of the selected math policy.
    result.compile_options = {"FLAGS: --expt-relaxed-constexpr": 1}
    return result


@lru_cache(maxsize=256)
def _softmax_v1_cls(length, log=False, zero_all_neg_inf=False, bf16_opmath=False):
    # The generated Function class and CUDA source depend only on the reduced
    # length and log mode. Building both inside every softmax call added tens of
    # microseconds of Python graph-construction overhead even after the kernel
    # was compiled, which is material for transformer attention. Cache the
    # immutable class while still creating a fresh Function instance per call.
    _, tnum = _softmax_schedule(length)
    per_thread = (length-1) // tnum + 1
    ILP = 1
    for ilp in [8,4,2]:
        if length % tnum == 0 and per_thread % ilp == 0:
            ILP = ilp
            per_thread //= ILP
            break
    for_loop = f"""
    #pragma unroll
    for (int i=0; i<{per_thread}; i++)
    """
    if length % tnum != 0:
        for_loop += f"if ((i*{tnum}+threadIdx.x)*{ILP} < len)\n"

    # BF16 storage is packed as before, but subtraction/exp/division stay
    # FP32 until the final output conversion, like the FP32 kernel.
    work_type = "float" if bf16_opmath else "in0_type"
    log_type = "float32" if bf16_opmath else "@in0_type"
    load = f"vload<sizeof(in0_type)*{ILP}>(v[i], &x[id+(i*{tnum}+threadIdx.x)*{ILP}]);"
    store = f"vload<sizeof(in0_type)*{ILP}>(&y[id+(i*{tnum}+threadIdx.x)*{ILP}], v[i]);"
    if bf16_opmath:
        load = f"""{{
            in0_type packed[{ILP}];
            vload<sizeof(in0_type)*{ILP}>(packed, &x[id+(i*{tnum}+threadIdx.x)*{ILP}]);
            #pragma unroll
            for (int j=0; j<{ILP}; j++) v[i][j] = float(packed[j]);
        }}"""
        store = f"""{{
            in0_type packed[{ILP}];
            #pragma unroll
            for (int j=0; j<{ILP}; j++) packed[j] = in0_type(v[i][j]);
            vload<sizeof(in0_type)*{ILP}>(&y[id+(i*{tnum}+threadIdx.x)*{ILP}], packed);
        }}"""

    # Only BF16 backward changes opmath. Keep the legacy source generated for
    # other dtypes; preserve the Native product temporary and final BF16 store.
    grad_load = f"""
        vload<sizeof(in0_type)*{ILP}>(vx[i], &x[id+(i*{tnum}+threadIdx.x)*{ILP}]);
        vload<sizeof(in0_type)*{ILP}>(vy[i], &y[id+(i*{tnum}+threadIdx.x)*{ILP}]);
    """
    grad_store = f"""vload<sizeof(in0_type)*{ILP}>(
            &z[id+(i*{tnum}+threadIdx.x)*{ILP}], vx[i]);"""
    grad_sum = "float(vy[i][j])" if log else "float(vx[i][j]*vy[i][j])"
    grad_value = ("vy[i][j] - in0_type(expf(vx[i][j]) * reduce_var)" if log
                  else "vx[i][j] * (vy[i][j] - in0_type(reduce_var))")
    if bf16_opmath:
        grad_load = f"""
        in0_type packed_x[{ILP}];
        in1_type packed_y[{ILP}];
        vload<sizeof(in0_type)*{ILP}>(packed_x, &x[id+(i*{tnum}+threadIdx.x)*{ILP}]);
        vload<sizeof(in1_type)*{ILP}>(packed_y, &y[id+(i*{tnum}+threadIdx.x)*{ILP}]);
        #pragma unroll
        for (int j=0; j<{ILP}; j++) {{
            vx[i][j] = float(packed_x[j]);
            vy[i][j] = float(packed_y[j]);
        }}
        """
        grad_store = f"""{{
            out0_type packed[{ILP}];
            #pragma unroll
            for (int j=0; j<{ILP}; j++) packed[j] = out0_type(vx[i][j]);
            vload<sizeof(out0_type)*{ILP}>(
                &z[id+(i*{tnum}+threadIdx.x)*{ILP}], packed);
        }}"""
        # Native softmax first stores grad * output in BF16, then promotes
        # that rounded temporary for the FP32 reduction and subtraction.
        # Log-softmax has no such product temporary.
        grad_sum = ("vy[i][j]" if log else
                    "(vy[i][j] = float(in0_type(vy[i][j] * vx[i][j])))")
        grad_value = ("vy[i][j] - expf(vx[i][j]) * reduce_var" if log
                      else "vy[i][j] - vx[i][j] * reduce_var")

    class CodeSoftmax(jt.Function):
        def execute(self, x):
            if (length <= 2048 and dtype_name(x.dtype) in ("float32", "bfloat16")
                    and dispatch_context(x).backend == "cuda"):
                self.save_vars = _short_softmax_forward(x, length, log, zero_all_neg_inf)
                return self.save_vars
            self.save_vars = jt.code(x.shape, x.dtype, [x], cuda_header=f'''
#include <{library_resource('cub', 'home')}cub/cub.cuh>
#include <type/fp16_compute.h>
''', cuda_src=f'''
__global__ void kernel(in0_type* x, out0_type* y, int len) {{
    typedef cub::BlockReduce<float, {tnum}> BlockReduce;
    constexpr int need_log = {int(log)};
    constexpr int zero_neg_inf = {int(zero_all_neg_inf)};
    __shared__ typename BlockReduce::TempStorage temp_storage;

    int id = blockIdx.x * len;
    {work_type} v[{per_thread}][{ILP}];
    {for_loop}
        {load}
    // v[i] = x[id+i*{tnum}+threadIdx.x];
    float v1 = -INFINITY;
    {for_loop}
        #pragma unroll
        for (int j=0; j<{ILP}; j++) {{
            v1 = ::max(v1, float(v[i][j]));
        }}
    __shared__ float vmax;
#if CUB_VERSION >= 300000
    auto tmp = BlockReduce(temp_storage).Reduce(v1, ::cuda::maximum<>());
#else
    auto tmp = BlockReduce(temp_storage).Reduce(v1, cub::Max());
#endif
    if (threadIdx.x == 0)
        vmax = tmp;
    __syncthreads();

    v1 = 0;
    {for_loop}
        #pragma unroll
        for (int j=0; j<{ILP}; j++) {{
            if (zero_neg_inf && !need_log && vmax == -INFINITY) {{
                v[i][j] = 0.0f;
            }} else if (need_log) {{
                v[i][j] = float(v[i][j]) - vmax;
                v1 += expf(float(v[i][j]));
            }} else {{
                v[i][j] = expf(float(v[i][j]) - vmax);
                v1 += float(v[i][j]);
            }}
        }}

    tmp = BlockReduce(temp_storage).Sum(v1);
    __shared__ float vsum;
    if (threadIdx.x == 0)
        vsum = tmp;
    __syncthreads();

    {for_loop}
        #pragma unroll
        for (int j=0; j<{ILP}; j++) {{
            if (zero_neg_inf && !need_log && vmax == -INFINITY)
                v[i][j] = 0.0f;
            else if (need_log)
                v[i][j] = v[i][j] - @expand_op(log,{log_type},vsum);
            else
                v[i][j] = float(v[i][j])/vsum;
        }}
    {for_loop}
        {store}
}}
int len = in0->shape[in0->shape.size()-1];
int bnum = in0->numel() / len;
cudaGetLastError();
if (bnum) {{
    kernel<<<bnum, {tnum}>>>(in0_p, out0_p, len);
    CHECK(0 == cudaGetLastError());
}}
''')
            return self.save_vars

        def grad(self, grad_x):
            x = self.save_vars
            # Non-vectorized register kernels above roughly 48K columns spill
            # heavily in backward (for example, 255 registers at 65535). Keep
            # their faster register-resident forward, but use the bounded
            # streaming reduction for backward. Aligned ILP paths such as
            # 65536 remain faster with the register kernel.
            if length > 49152 and ILP == 1:
                return _softmax_streaming_grad(x, grad_x, 512, log)
            return jt.code(x.shape, x.dtype, [x, grad_x], cuda_header=f'''
#include <{library_resource('cub', 'home')}cub/cub.cuh>
#include <type/fp16_compute.h>
''', 
                cuda_src=f"""
__global__ void kernel(in0_type* x, in1_type* y, out0_type* z, int len) {{
    int id = blockIdx.x * len;
    {work_type} vx[{per_thread}][{ILP}];
    {work_type} vy[{per_thread}][{ILP}];
    {for_loop} {{
        {grad_load}
    }}
    float v1 = 0;
    {for_loop} 
        #pragma unroll
        for (int j=0; j<{ILP}; j++)
            v1 += {grad_sum};

    typedef cub::BlockReduce<float, {tnum}> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    auto tmp = BlockReduce(temp_storage).Sum(v1);
    __shared__ float reduce_var;
    if (threadIdx.x == 0)
        reduce_var = tmp;
    __syncthreads();

    {for_loop}
        #pragma unroll
        for (int j=0; j<{ILP}; j++)
            vx[i][j] = {grad_value};

    {for_loop}
        {grad_store}
}}
int len = in0->shape[in0->shape.size()-1];
int bnum = in0->numel() / len;
cudaGetLastError();
if (bnum) {{
    kernel<<<bnum, {tnum}>>>(in0_p, in1_p, out0_p, len);
    CHECK(0 == cudaGetLastError());
}}
""")
    return CodeSoftmax


@lru_cache(maxsize=8)
def _softmax_streaming_cls(threads, log=False, zero_all_neg_inf=False):
    # Large vocabularies cannot keep a complete row in registers without
    # spilling or exceeding the per-block register limit. Re-read logits for
    # max, exp-sum and output instead; this remains one launch and bounds
    # register use independently of vocabulary size.
    class CodeSoftmaxStreaming(jt.Function):
        def execute(self, x):
            self.save_vars = jt.code(
                x.shape,
                x.dtype,
                [x],
                cuda_header=f'''
#include <{library_resource('cub', 'home')}cub/cub.cuh>
#include <type/fp16_compute.h>
''',
                cuda_src=f'''
__global__ void kernel(in0_type* x, out0_type* y, int len) {{
    typedef cub::BlockReduce<float, {threads}> BlockReduce;
    constexpr int need_log = {int(log)};
    constexpr int zero_neg_inf = {int(zero_all_neg_inf)};
    __shared__ typename BlockReduce::TempStorage storage;
    __shared__ float row_max;
    __shared__ float row_sum;
    int base = blockIdx.x * len;

    float local = -INFINITY;
    for (int col = threadIdx.x; col < len; col += blockDim.x)
        local = ::max(local, float(x[base + col]));
#if CUB_VERSION >= 300000
    float reduced = BlockReduce(storage).Reduce(local, ::cuda::maximum<>());
#else
    float reduced = BlockReduce(storage).Reduce(local, cub::Max());
#endif
    if (threadIdx.x == 0) row_max = reduced;
    __syncthreads();

    local = 0.0f;
    for (int col = threadIdx.x; col < len; col += blockDim.x)
        local += (zero_neg_inf && !need_log && row_max == -INFINITY)
            ? 0.0f : expf(float(x[base + col]) - row_max);
    reduced = BlockReduce(storage).Sum(local);
    if (threadIdx.x == 0) row_sum = reduced;
    __syncthreads();

    for (int col = threadIdx.x; col < len; col += blockDim.x) {{
        float shifted = float(x[base + col]) - row_max;
        y[base + col] = (zero_neg_inf && !need_log && row_max == -INFINITY)
            ? out0_type(0.0f) : need_log
            ? out0_type(shifted - logf(row_sum))
            : out0_type(expf(shifted) / row_sum);
    }}
}}
int len = in0->shape[in0->shape.size()-1];
int rows = in0->numel() / len;
if (rows) {{
    kernel<<<rows, {threads}>>>(in0_p, out0_p, len);
    CHECK(0 == cudaGetLastError());
}}
''')
            return self.save_vars

        def grad(self, grad_x):
            x = self.save_vars
            return _softmax_streaming_grad(x, grad_x, threads, log)
    return CodeSoftmaxStreaming


@optional_kernel("nn.softmax", "cuda", dtypes=("float16", "bfloat16", "float32"),
                 supports=_supports_softmax)
def _softmax_v1(a, log=False, zero_all_neg_inf=False, dim=-1):
    length = int(a.shape[-1])
    kind, threads = _softmax_schedule(length)
    cls = (_softmax_v1_cls(length, bool(log), bool(zero_all_neg_inf),
                           dtype_name(a.dtype) == "bfloat16")
           if kind == "register" else
           _softmax_streaming_cls(threads, bool(log), bool(zero_all_neg_inf)))
    return cls()(a)


def softmax_v1(a, log=False, zero_all_neg_inf=False):
    return _softmax_v1(a, log=log, zero_all_neg_inf=zero_all_neg_inf)


class _MathSoftmaxBackward(jt.Function):
    """Compute a rounded probability product followed by one fused subtraction."""

    def execute(self, p, g):
        self.saved = p, g
        return jt.code(p.shape, p.dtype, [p, g], cuda_src=r"""
__global__ void math_softmax_grad(const float* p, const float* g, float* dx,
                                  int64_t rows, int width) {
    int lane = threadIdx.x % 32;
    int64_t row = int64_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    int64_t base = row * width;
    float sum = 0.0f;
    for (int j = lane; j < width; j += 32)
        sum += __fmul_rn(p[base+j], g[base+j]);
    for (int step = 16; step > 0; step >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, step);
    for (int j = lane; j < width; j += 32) {
        float value = p[base+j];
        dx[base+j] = __fmaf_rn(-value, sum, __fmul_rn(value, g[base+j]));
    }
}
int width = in0->shape[in0->shape.size()-1];
int64_t rows = in0->numel() / width;
if (rows) {
    math_softmax_grad<<<(rows+3)/4, 128>>>(in0_p, in1_p, out0_p, rows, width);
    CHECK(0 == cudaGetLastError());
}
""")

    def grad(self, upstream):
        p, g = self.saved
        centered = upstream - (upstream * p).sum([-1], keepdims=True)
        return (centered * g - upstream * (p * g).sum([-1], keepdims=True),
                centered * p)



class _UnalignedMathSoftmaxBackward(_MathSoftmaxBackward):
    """Use scalar edges and ordered warp sums for incomplete four-float vectors."""

    def execute(self, p, g):
        self.saved = p, g
        return jt.code(p.shape, p.dtype, [p, g], cuda_src=r"""
__global__ void ordered_backward(const float* p,const float* g,float* dx,int N){
 __shared__ float partial[256];
 __shared__ float total;
 int t=threadIdx.x, threads=blockDim.x;
 int64_t base=int64_t(N)*blockIdx.x;
 float sum=0;
 // Scalar prefix aligns the next warp load. Vectorize only full CTA tiles.
 int shift=base%4;
 int begin=shift?threads-shift:0;
 if(shift && t>=shift){
  int64_t k=base+t-shift;
  sum=__fmul_rn(p[k],g[k]);
 }
 int end=begin+(N-begin)/(4*threads)*(4*threads);
 for(int j=begin+4*t;j<end;j+=4*threads){
  for(int i=0;i<4;i++){
   int64_t k=base+j+i;
   sum=__fadd_rn(sum,__fmul_rn(p[k],g[k]));
  }
 }
 for(int j=end+t;j<N;j+=threads){
  int64_t k=base+j;
  sum=__fadd_rn(sum,__fmul_rn(p[k],g[k]));
 }
 partial[t]=sum;
 __syncthreads();
 // This path uses ordered sums inside each warp and across warp totals.
 if(t<threads/32){
  float local=0;
  for(int i=0;i<32;i++)local=__fadd_rn(local,partial[32*t+i]);
  __syncwarp(threads==128 ? 0x0f : 0xff);
  partial[t]=local;
 }
 __syncthreads();
 if(t==0){
  float x=0;
  for(int i=0;i<threads/32;i++)x=__fadd_rn(x,partial[i]);
  total=x;
 }
 __syncthreads();
 for(int j=t;j<N;j+=threads){
  int64_t k=base+j;
  dx[k]=__fmaf_rn(-p[k],total,__fmul_rn(p[k],g[k]));
 }
}
int width = in0->shape[in0->shape.size()-1];
int64_t rows = in0->numel() / width;
if (rows) {
    int threads = width < 1032 ? 128 : 256;
    ordered_backward<<<rows,threads>>>(in0_p,in1_p,out0_p,width);
    CHECK(0 == cudaGetLastError());
}
""")


class _WideMathSoftmaxBackward(_MathSoftmaxBackward):
    """Reduce four adjacent FP32 products per lane before the block sum."""

    def execute(self, p, g):
        self.saved = p, g
        return jt.code(p.shape, p.dtype, [p, g], cuda_src=r"""
__device__ float addwarp(float x) {
 for(int delta=16;delta;delta>>=1)x=__fadd_rn(x,__shfl_xor_sync(0xffffffff,x,delta));
 return x;
}
__global__ void wide_backward(const float* p,const float* g,float* dx,int N){
 __shared__ float partial[8];
 __shared__ float total;
 int t=threadIdx.x;
 int64_t base=int64_t(N)*blockIdx.x;
 float sum=0;
 for(int j=4*t;j<N;j+=1024){
  for(int i=0;i<4;i++){
   int64_t k=base+j+i;
   sum=__fadd_rn(sum,__fmul_rn(p[k],g[k]));
  }
 }
 sum=addwarp(sum);
 if(!(t%32))partial[t/32]=sum;
 __syncthreads();
 if(t<32){
  float all=addwarp(t<8?partial[t]:0);
  if(!t)total=all;
 }
 __syncthreads();
 for(int j=t;j<N;j+=256){
  int64_t k=base+j;
  dx[k]=__fmaf_rn(-p[k],total,__fmul_rn(p[k],g[k]));
 }
}

int width = in0->shape[in0->shape.size()-1];
int64_t rows = in0->numel() / width;
if (rows) {
    wide_backward<<<rows,256>>>(in0_p,in1_p,out0_p,width);
    CHECK(0 == cudaGetLastError());
}
""")


class _WideMathSoftmax(jt.Function):
    """Keep the warp forward and vectorized backward reduction orders distinct."""

    def execute(self, scores):
        self.scores = scores
        return jt.code(scores.shape, scores.dtype, [scores], cuda_src=r"""
__device__ float addwarp(float x) {
 for(int delta=16;delta;delta>>=1)x=__fadd_rn(x,__shfl_xor_sync(0xffffffff,x,delta));
 return x;
}
__global__ void wide_normalize(const float* x,float* p,int N) {
 int t=threadIdx.x;
 int64_t base=int64_t(N)*blockIdx.x;
 float peak=-INFINITY,total=0;
 for(int j=t;j<N;j+=32)peak=fmaxf(peak,x[base+j]);
 for(int d=16;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
 if(peak==-INFINITY)peak=0;
 for(int j=t;j<N;j+=32){
  float z=expf(x[base+j]-peak);
  p[base+j]=z;
  total=__fadd_rn(total,z);
 }
 total=addwarp(total);
 for(int j=t;j<N;j+=32)p[base+j]=total==0?0:__fdiv_rn(p[base+j],total);
}

int width = in0->shape[in0->shape.size()-1];
int64_t rows = in0->numel() / width;
if (rows) {
    wide_normalize<<<rows,32>>>(in0_p,out0_p,width);
    CHECK(0 == cudaGetLastError());
}
""")

    def grad(self, upstream):
        p = _WideMathSoftmax.apply(self.scores)
        if p.shape[-1] <= 1024:
            return _MathSoftmaxBackward.apply(p, upstream)
        return _wide_backward(p, upstream)


def _wide_backward(p, g):
    kernel = _UnalignedMathSoftmaxBackward if p.shape[-1] % 4 else _WideMathSoftmaxBackward
    return kernel.apply(p, g)


def _wide_training_shape(x):
    return (x.ndim and 1024 < x.shape[-1] <= 2048
            and x.numel() // x.shape[-1] <= 2147483647)


@optional_kernel("nn.math_softmax_training", "cuda", dtypes=("float32",))
def _math_softmax_training(scores):
    if (scores.ndim and 32 <= scores.shape[-1] <= 2048
            and scores.numel() // scores.shape[-1] <= 2147483647):
        return _WideMathSoftmax.apply(scores)
    return None


@optional_kernel("nn.math_softmax_backward", "cuda", dtypes=("float32",))
def _math_softmax_backward(p, g):
    if p.shape == g.shape and _wide_training_shape(p):
        return _wide_backward(p, g)
    if p.shape != g.shape or not p.ndim or not 32 <= p.shape[-1] <= 1024:
        return None
    return _MathSoftmaxBackward.apply(p, g)


@optional_kernel("nn.math_softmax_inference", "cuda", dtypes=("float32",))
def _math_softmax_inference(scores):
    """Use scalar loads and descending warp reductions for wide FP32 attention."""
    if not scores.ndim or not 1024 < scores.shape[-1] <= 4096:
        return None
    return jt.code(scores.shape, scores.dtype, [scores], cuda_src=r"""
__global__ void wide_math_softmax(const float* x, float* y, int width) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int64_t start = int64_t(blockIdx.x) * width;
    // One partial per warp. A shorter block changes FP32 summation order
    // on dense masks even when windowed attention agrees.
    __shared__ float part[32];
    __shared__ float total;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        m = fmaxf(m, x[start + j]);
    for (int i = 16; i; i >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, i));
    if (!lane) part[warp] = m;
    __syncthreads();
    m = part[lane];
    for (int i = 16; i; i >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, i));
    __syncthreads();
    // A fully masked row has zero weight. Keep NaNs visible.
    if (m == -INFINITY) m = 0.0f;
    float local = 0.0f;
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        local = __fadd_rn(local, expf(x[start + j] - m));
    for (int i = 16; i; i >>= 1)
        local = __fadd_rn(local, __shfl_xor_sync(0xffffffff, local, i));
    if (!lane) part[warp] = local;
    __syncthreads();
    if (!warp) {
        local = part[lane];
        for (int i = 16; i; i >>= 1)
            local = __fadd_rn(local, __shfl_xor_sync(0xffffffff, local, i));
        if (!lane) total = local;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        y[start + j] = total == 0.0f ? 0.0f : __fdiv_rn(expf(x[start + j] - m), total);
}
int width = in0->shape[in0->shape.size()-1];
int64_t rows = in0->numel() / width;
if (rows) {
    wide_math_softmax<<<rows, 1024>>>(in0_p, out0_p, width);
    CHECK(0 == cudaGetLastError());
}
""")
