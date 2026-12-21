"""CUDA ATen out-reduction keeps storage and BF16 FP32 accumulation."""
import functools
import numpy as np
import pytest
import torch
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

_SOURCE = r"""
#include <torch/extension.h>

std::tuple<at::Tensor, at::Tensor, at::Tensor, bool, bool>
reduce_aliases(at::Tensor input, at::Tensor out, std::vector<int64_t> dims) {
    auto alias = out;
    auto storage_alias = out.reshape(out.sizes());
    auto before = out.data_ptr();
    (void)storage_alias.data_ptr();
    auto& returned = at::sum_out(out, input, dims);
    return {out, alias, storage_alias, &returned == &out,
            out.data_ptr() == before && alias.data_ptr() == before
                && storage_alias.data_ptr() == before};
}

at::Tensor reduce_lazy(at::Tensor input, std::vector<int64_t> dims,
                       std::vector<int64_t> shape) {
    auto out = at::empty(shape, input.options());
    at::sum_out(out, input, dims);
    return out;
}

at::Tensor factory(at::Tensor input, int kind, bool requires_grad) {
    auto options = input.options().requires_grad(requires_grad);
    if (kind == 0) return at::empty(input.sizes(), options);
    if (kind == 1) return at::empty_like(input, options);
    return at::empty_like(input);
}

void reduce_trainable_out(at::Tensor input) {
    auto out = at::empty({2, 4}, input.options().requires_grad(true));
    at::sum_out(out, input, {1});
}

std::tuple<std::vector<int64_t>, std::vector<int64_t>, bool>
layout(at::Tensor input) {
    std::vector<int64_t> positive, negative;
    for (int64_t i = 0; i < input.dim(); ++i) {
        positive.push_back(input.stride(i));
        negative.push_back(input.stride(-1-i));
    }
    return {positive, negative, input.is_contiguous()};
}
int64_t layout_stride(at::Tensor input, int64_t dimension) {
    return input.stride(dimension);
}
at::Tensor read_strided_cuda(at::Tensor input);

void reduce_mutable(at::Tensor input, at::Tensor out, std::vector<int64_t> dims) {
    at::sum_out(out, input, dims);
}
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

__global__ void read_strided_kernel(const float* input, float* output,
        int64_t count, int64_t n1, int64_t n2,
        int64_t s0, int64_t s1, int64_t s2) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int64_t k = i % n2, j = (i / n2) % n1, b = i / (n1 * n2);
    output[i] = input[b*s0 + j*s1 + k*s2];
}
at::Tensor read_strided_cuda(at::Tensor input) {
    TORCH_CHECK(input.dim() == 3 && input.scalar_type() == at::kFloat,
                "layout test needs a 3D FP32 tensor");
    auto output = at::empty(input.sizes(), input.options());
    auto count = input.numel();
    read_strided_kernel<<<(count+127)/128, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), count,
        input.size(1), input.size(2), input.stride(0), input.stride(1), input.stride(2));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "layout read kernel launch failed");
    return output;
}
"""


@functools.lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load_inline
    return load_inline('jittor_cuda_sum_out_contract', cpp_sources=_SOURCE,
                       cuda_sources=_CUDA_SOURCE,
                       functions=['reduce_aliases', 'reduce_lazy', 'reduce_mutable',
                                  'factory', 'reduce_trainable_out', 'layout',
                                  'layout_stride', 'read_strided_cuda'],
                       extra_cflags=['-std=c++17'], verbose=False)


def cuda_required():
    if not torch.cuda.is_available():
        pytest.skip('sum_out contract requires actual CUDA')
    assert bool(jt.flags.use_cuda)


def values(shape, dtype):
    # All inputs are BF16-exact; a BF16 accumulator loses the isolated 1.
    raw = np.zeros(shape, dtype=np.float32)
    axis = len(shape) - 2
    index = [slice(None)] * len(shape)
    for coordinate, value in [(0, 4096.), (1, 1.), (2, -4096.)]:
        index[axis] = coordinate
        raw[tuple(index)] = value
    return torch.tensor(raw, dtype=dtype, device='cuda'), raw


@pytest.mark.parametrize('shape,axis', [((1, 120, 2, 7, 64), 3),
                                      ((120, 2, 7, 64), 2)])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_grouped_sum_preserves_cpp_alias_storage_and_values(shape, axis, dtype):
    cuda_required()
    x, raw = values(shape, dtype)
    expected = raw.sum(axis=axis, dtype=np.float32)
    out = torch.empty(expected.shape, dtype=dtype, device='cuda')
    initial = jt.core.backend_fallback_count()
    with forbid_backend_fallbacks(), jt.flag_scope(amp_reg=32):
        outputs = extension().reduce_aliases(x, out, [axis])
        assert outputs[3] and outputs[4], 'out reference/storage identity changed'
        for value in outputs[:3]:
            assert value.dtype == dtype and str(value.device) == 'cuda:0'
            for _ in range(3):
                torch.cuda.synchronize()
                np.testing.assert_array_equal(value.float().cpu().numpy(), expected)
    assert jt.core.backend_fallback_count() == initial


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_lazy_output_repeated_writes_and_negative_axis(dtype):
    cuda_required()
    x, raw = values((2, 3, 7, 8), dtype)
    expected = raw.sum(axis=2, dtype=np.float32)
    mod = extension()
    with forbid_backend_fallbacks():
        result = mod.reduce_lazy(x, [-2], list(expected.shape))
        for _ in range(3):
            torch.cuda.synchronize()
            np.testing.assert_array_equal(result.float().cpu().numpy(), expected)
        # Explicit existing mutable boundary; do not promise default cloned
        # Python extension inputs acquire new write-through semantics.
        result._jittor_torch_ext_mutable = True
        mod.reduce_mutable(x, result, [2])
        np.testing.assert_array_equal(result.float().cpu().numpy(), expected)
        x2 = x * 2
        mod.reduce_mutable(x2, result, [-2])
        for _ in range(3):
            torch.cuda.synchronize()
            np.testing.assert_array_equal(result.float().cpu().numpy(), expected * 2)


def test_float32_values_match_independent_numpy_reduction():
    cuda_required()
    raw = np.random.RandomState(20261210).normal(size=(2, 5, 7, 8)).astype(np.float32)
    x = torch.tensor(raw, device='cuda')
    expected = raw.sum(axis=(1, 2), dtype=np.float32)
    with forbid_backend_fallbacks():
        result = extension().reduce_lazy(x, [1, -2], list(expected.shape))
        np.testing.assert_allclose(result.cpu().numpy(), expected, rtol=1.3e-6, atol=1e-5)


@pytest.mark.parametrize('kind', ['shape', 'dtype', 'duplicate', 'axis', 'cpu',
                                 'input_layout', 'out_layout'])
def test_unsupported_contract_is_rejected_before_write(kind):
    cuda_required()
    x = torch.ones((2, 3, 4), device='cuda')
    out = torch.full((2, 4), -7., device='cuda')
    dims = [1]
    messages = dict(shape='out shape', dtype='matching BF16 or FP32',
                    duplicate='duplicate', axis='axis out of range', cpu='CUDA tensors only',
                    input_layout='contiguous', out_layout='contiguous')
    if kind == 'shape':
        out = torch.full((4, 2), -7., device='cuda')
    elif kind == 'dtype':
        out = out.to(dtype=torch.bfloat16)
    elif kind == 'duplicate':
        dims = [1, -2]
    elif kind == 'axis':
        dims = [3]
    elif kind == 'cpu':
        x = torch.ones((2, 3, 4), device='cpu')
    elif kind == 'input_layout':
        x = x.transpose(0, 1)
        x._jittor_torch_ext_readonly_borrow = True
    elif kind == 'out_layout':
        out = torch.full((4, 2), -7., device='cuda').transpose(0, 1)
        out._jittor_torch_ext_mutable = True
    before = out.float().cpu().numpy().copy()
    with forbid_backend_fallbacks(), pytest.raises(RuntimeError, match=messages[kind]):
        extension().reduce_mutable(x, out, dims)
    np.testing.assert_array_equal(out.float().cpu().numpy(), before)


@pytest.mark.parametrize('kind', [0, 1, 2])
def test_factory_default_is_stopped_leaf_even_for_trainable_input(kind):
    cuda_required()
    x = torch.ones((2, 3), device='cuda', requires_grad=True)
    with forbid_backend_fallbacks():
        value = extension().factory(x, kind, False)
        assert not value.requires_grad and value.is_leaf and value.grad_fn is None
        assert value.dtype == x.dtype and value.shape == x.shape
        value.fill_(3.)
        np.testing.assert_array_equal(value.cpu().numpy(), np.full((2, 3), 3.))


@pytest.mark.parametrize('kind', [0, 1])
@pytest.mark.parametrize('factory_no_grad', [False, True])
def test_explicit_factory_leaf_supports_autograd_and_backward(kind, factory_no_grad):
    cuda_required()
    x = torch.ones((2, 3), device='cuda')
    with forbid_backend_fallbacks():
        with torch.no_grad() if factory_no_grad else torch.enable_grad():
            value = extension().factory(x, kind, True)
        assert value.requires_grad and value.is_leaf and value.grad_fn is None
        with torch.no_grad():
            value.fill_(2.)
        expected = np.full((2, 3), 4., dtype=np.float32)
        gradient, = torch.autograd.grad((value * value).sum(), (value,))
        np.testing.assert_array_equal(gradient.cpu().numpy(), expected)
        (value * value).sum().backward()
        assert value.grad is not None
        np.testing.assert_array_equal(value.grad.cpu().numpy(), expected)


def test_explicit_factory_leaf_still_rejects_inplace_sum_out():
    cuda_required()
    x = torch.ones((2, 3, 4), device='cuda')
    with forbid_backend_fallbacks(), pytest.raises(RuntimeError, match='leaf Variable that requires grad'):
        extension().reduce_trainable_out(x)


@pytest.mark.parametrize('kind', [0, 1])
def test_integer_factory_explicit_grad_is_rejected(kind):
    cuda_required()
    x = torch.ones((2, 3), dtype=torch.int64, device='cuda')
    with forbid_backend_fallbacks(), pytest.raises(RuntimeError, match='floating point'):
        extension().factory(x, kind, True)


@pytest.mark.parametrize('kind', ['contiguous', 'transpose', 'offset', 'last_axis_stride'])
def test_real_layout_and_offset_drive_cuda_pointer_reads(kind):
    cuda_required()
    base = torch.arange(70, dtype=torch.float32, device='cuda').reshape(2, 5, 7)
    value = dict(contiguous=base, transpose=base.transpose(1, 2),
                 offset=base[:, 1:4, :], last_axis_stride=base[:, :, ::2])[kind]
    value.sync()
    value._jittor_torch_ext_readonly_borrow = True
    expected = value.cpu().numpy().copy()
    expected_strides = list(value.stride())
    with forbid_backend_fallbacks():
        positive, negative, contiguous = extension().layout(value)
        assert positive == expected_strides
        assert negative == expected_strides[::-1]
        assert contiguous == value.is_contiguous()
        result = extension().read_strided_cuda(value)
        torch.cuda.synchronize()
        assert isinstance(result, torch.Tensor) and str(result.device) == 'cuda:0'
        np.testing.assert_array_equal(result.cpu().numpy(), expected)


@pytest.mark.parametrize('dimension', [-4, 3])
def test_stride_rejects_invalid_dimension(dimension):
    cuda_required()
    value = torch.empty((2, 3, 4), device='cuda')
    with forbid_backend_fallbacks(), pytest.raises(RuntimeError, match='stride dimension out of range'):
        extension().layout_stride(value, dimension)


@pytest.mark.parametrize('dimension', [-1, 0])
def test_scalar_stride_rejects_dimension(dimension):
    cuda_required()
    value = torch.tensor(1., device='cuda')
    with forbid_backend_fallbacks(), pytest.raises(RuntimeError, match='stride dimension out of range'):
        extension().layout_stride(value, dimension)


@pytest.mark.parametrize('ambient_amp', [0, 32, 64])
@pytest.mark.parametrize('axis', [3, -2])
def test_grouped_bf16_sum_rounding_order_is_repeatable(ambient_amp, axis):
    cuda_required()
    # Exact BF16 values with a wide exponent range: FP32 accumulation order
    # can cross a BF16 rounding midpoint even with only seven inputs.
    witness = np.array([1., 2.**-8, 2., -2., 2.**-23, -2.**-23, 0.],
                       dtype=np.float32)
    shape = (1, 120, 2, 7, 64)
    raw = np.empty(shape, dtype=np.float32)
    for g in range(7):
        raw[:, :, :, g, :] = witness[g]
    for offset in range(7):
        raw[:, offset::7, :, :, :] = np.roll(witness, offset)[None, None, None, :, None]
    # Native short non-last-axis CUDA sum uses four FP32 accumulators.
    partial = [np.zeros((1, 120, 2, 64), dtype=np.float32) for _ in range(4)]
    for g in range(7):
        partial[g % 4] = np.add(partial[g % 4], raw[:, :, :, g, :], dtype=np.float32)
    expected = partial[0]
    for value in partial[1:]:
        expected = np.add(expected, value, dtype=np.float32)
    bits = expected.view(np.uint32)
    expected = ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1))
                & np.uint32(0xffff0000)).view(np.float32)
    x = torch.tensor(raw, dtype=torch.bfloat16, device='cuda')
    out = torch.empty(expected.shape, dtype=torch.bfloat16, device='cuda')
    initial = jt.core.backend_fallback_count()
    mod = extension()
    with forbid_backend_fallbacks():
        for _ in range(12):
            with jt.flag_scope(amp_reg=ambient_amp):
                results = mod.reduce_aliases(x, out, [axis])
            assert results[3] and results[4]
            for result in results[:3]:
                assert result.dtype == torch.bfloat16 and str(result.device) == 'cuda:0'
                np.testing.assert_array_equal(result.float().cpu().numpy(), expected)
    assert jt.core.backend_fallback_count() == initial


def test_packed_gqa_uses_dense_bf16_reduction_order():
    cuda_required()
    # Lane zero cancels before lane one contributes its unit.
    raw = np.zeros((8, 4, 7, 128), dtype=np.float32)
    raw[:, :, 0, :] = 2 ** 25
    raw[:, :, 1, :] = 1
    raw[:, :, 4, :] = -(2 ** 25)
    with forbid_backend_fallbacks():
        x = torch.tensor(raw, dtype=torch.bfloat16, device='cuda')
        result = extension().reduce_lazy(x, [-2], [8, 4, 128])
        np.testing.assert_array_equal(result.float().cpu().numpy(),
                                      np.ones((8, 4, 128), dtype=np.float32))
