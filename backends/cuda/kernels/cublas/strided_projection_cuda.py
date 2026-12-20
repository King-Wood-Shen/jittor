"""BF16 sequence-major attention projections with shared matrix storage."""

import jittor as jt
from jittor._core.dtypes import dtype_name
from .lt_linear_cuda import _CUDA_BUILD, _HEADER, _on_the_device


def strided_projection_cuda(x, weight, bias, *, fold):
    """Return None unless x is a transposed batch-first inference input."""
    if not (_CUDA_BUILD and jt.flags.use_cuda and jt.flags.no_grad
            and bias is not None and x.ndim == 3 and weight.ndim == 2
            and bias.ndim == 1 and not x._storage_is_contiguous()):
        return None
    length, batch, width = map(int, x.shape)
    out = int(weight.shape[0])
    if (min(length, batch, width, out) <= 0
            or max(length * width, out, batch) >= 2**31
            or weight.shape[1] != width or bias.shape[0] != out
            or tuple(x._storage_strides()) != (width, length * width, 1)
            or not _on_the_device(x, weight, bias)
            or any(dtype_name(t.dtype) != "bfloat16" for t in (x, weight, bias))):
        return None

    if fold:
        # For a trainable weight, matmul folds all input rows into one
        # matrix even during inference. Bias follows BF16 rounding.
        rows = x.contiguous().reshape(length * batch, width)
        product = jt.nn.linear(rows, weight, None)
        return product.reshape(length, batch, out) + bias

    # Flattening length and batch changes cuBLAS's reduction order. Keep
    # one matrix per sequence position and broadcast the weight by stride 0.
    source = f"""
    float alpha = 1.f, beta = 0.f;
    cublasHandle_t handle = jt_blas_handle();
    CublasBf16ReductionGuard policy(handle, true);
    auto status = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        {out}, {batch}, {width}, &alpha,
        in1_p, CUDA_R_16BF, {width}, 0,
        in0_p, CUDA_R_16BF, {length * width}, {width}, &beta,
        out0_p, CUDA_R_16BF, {out}, {out * batch}LL,
        {length}, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    policy.restore();
    ASSERT(status == CUBLAS_STATUS_SUCCESS);
    """
    product = jt.code([length, batch, out], "bfloat16",
                      [x.permute(1, 0, 2).contiguous(), weight.contiguous()],
                      cuda_header=_HEADER, cuda_src=source)
    # Torch adds the bias to the rounded batched product.
    return product + bias
