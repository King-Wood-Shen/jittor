"""CUDA low-precision training SiLU with one FP32 opmath gradient boundary."""
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.dispatch import optional_kernel

_SILU_GRADIENT_SOURCE = r'''
__global__ static void silu_gradient(const float* input, const float* gradient,
                                     float* output, long long count) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += (long long)gridDim.x * blockDim.x) {
        float x = input[i], g = gradient[i];
        float s = 1.f / (1.f + expf(-x));
        output[i] = (g * s) * SILU_FACTOR;
    }
}
long long count = in0->num;
int blocks = (count + 255) / 256 < 4096 ? (count + 255) / 256 : 4096;
silu_gradient<<<blocks, 256>>>(in0_p, in1_p, out0_p, count);
CHECK(cudaGetLastError() == cudaSuccess);
'''

class _SiluGradient(jt.Function):
    cuda_source = _SILU_GRADIENT_SOURCE.replace('SILU_FACTOR', '(1.f + x * (1.f - s))')

    def execute(self, value, gradient):
        self.original_inputs = value, gradient
        with jt.flag_scope(amp_reg=0):
            return jt.code(value.shape, 'float32',
                           [value.contiguous(), gradient.contiguous()],
                           cuda_src=self.cuda_source)

    def grad(self, upstream):
        if upstream is None:
            return None, None
        value, gradient = self.original_inputs
        with jt.flag_scope(amp_reg=0):
            sigmoid = value.sigmoid()
            first = sigmoid * (1.0 + value * (1.0 - sigmoid))
            second = (sigmoid * (1.0 - sigmoid)
                      * (2.0 + value * (1.0 - 2.0 * sigmoid)))
            return upstream * gradient * second, upstream * first


class _HalfSiluGradient(_SiluGradient):
    # Keep the kernel declaration first so jt.code can lift it into the header.
    # The half derivative nearly cancels at x = -1.278 and needs one rounding.
    cuda_source = _SILU_GRADIENT_SOURCE.replace(
        'SILU_FACTOR', '__fmaf_rn(x, 1.f - s, 1.f)'
    ).replace('1.f / (1.f + expf(-x))', '__fdiv_rn(1.f, 1.f + expf(-x))')


class _SiluOpmath(jt.Function):
    gradient_op = _SiluGradient

    def execute(self, value):
        self.original_input = value
        # Preserve the forward expression and single outer BF16 cut.
        with jt.flag_scope(amp_reg=0):
            return value * value.sigmoid()

    def grad(self, gradient):
        if gradient is None:
            return None
        with jt.flag_scope(amp_reg=0):
            return self.gradient_op.apply(self.original_input, gradient)

_HALF_SILU_FORWARD = r'''
__global__ static void half_silu_forward(const float* x, float* out, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (long long)gridDim.x * blockDim.x) {
        out[i] = __fdiv_rn(x[i], 1.f + expf(-x[i]));
    }
}
long long n = in0->num;
int blocks = (n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096;
half_silu_forward<<<blocks, 256>>>(in0_p, out0_p, n);
CHECK(cudaGetLastError() == cudaSuccess);
'''


class _HalfSiluOpmath(_SiluOpmath):
    gradient_op = _HalfSiluGradient

    def execute(self, value):
        self.original_input = value
        # Half output can differ by one ULP if the reciprocal rounds first.
        # Keep the stable sigmoid derivative for very negative inputs.
        with jt.flag_scope(amp_reg=0):
            return jt.code(value.shape, 'float32', [value.contiguous()],
                           cuda_src=_HALF_SILU_FORWARD)


def _supports_silu_training(x, inplace=False):
    if not (isinstance(x, jt.Var) and dtype_name(x.dtype) in ('bfloat16', 'float16')
            and bool(getattr(jt.compiler, 'is_cuda', False))
            and jt.flags.use_cuda
            and (dtype_name(x.dtype) == 'float16' or (not jt.flags.no_grad and bool(x.requires_grad)))
            and (dtype_name(x.dtype) == "float16" or int(jt.flags.amp_reg) in (0, int(jt.amp_flags.prefer_bfloat16)))
            and x._storage_is_contiguous()):
        return False
    return (int(x.placement_backend) in (-1, 1)
            and all(int(size) > 0 for size in x.shape) and int(x.numel()) > 0)

@optional_kernel('nn.silu.training', 'cuda', dtypes=('bfloat16', 'float16'),
                 supports=_supports_silu_training)
def _silu_training_cuda(x, inplace=False):
    with jt.flag_scope(amp_reg=0):
        if dtype_name(x.dtype) == "float16":
            return _HalfSiluOpmath.apply(x.float32()).float16()
        return _SiluOpmath.apply(x.float32()).bfloat16()
