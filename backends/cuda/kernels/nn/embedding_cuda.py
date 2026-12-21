"""Ordered dense gradients for small CUDA BF16 embedding lookups."""
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.dispatch import optional_kernel
import jittor as jt


def _supports(ids, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse):
    return (
        padding_idx is None and max_norm is None and not sparse and not scale_grad_by_freq
        and isinstance(ids, jt.Var) and isinstance(weight, jt.Var)
        and dtype_name(ids.dtype) in ("int32", "int64")
        and dtype_name(weight.dtype) == "bfloat16" and _output_requires_grad(weight)
        and weight.ndim == 2 and 0 < int(weight.shape[1]) <= 65536
        and 0 < ids.numel() <= 3072 and weight._storage_is_contiguous()
    )


class _DenseRows(jt.Function):
    def execute(self, values, ids, rows):
        self.ids = ids
        width = int(values.shape[-1])
        return jt.code(
            (rows, width), values.dtype, [values.contiguous(), ids.contiguous()],
            cuda_src=r"""
            __global__ static void dense_rows(const in0_type *values, const in1_type *ids,
                    out0_type *out, int n, long long rows, int width) {
                // Each block owns disjoint columns. Within a group of 32 input
                // positions the first occurrence owns that row. Round the FP32
                // subtotal to BF16 before adding it to the previous BF16 value.
                const int col = blockIdx.x * 32 + threadIdx.x;
                for (int start = 0; start < n; start += 32) {
                    const int stop = min(n, start + 32);
                    for (int i = start + threadIdx.y; i < stop; i += blockDim.y) {
                        long long row = ids[i];
                        if (row < 0) row += rows;
                        if (row < 0 || row >= rows || col >= width) continue;
                        float sum = 0.0f;
                        bool first = true;
                        for (int j = start; j < stop; ++j) {
                            long long other = ids[j];
                            if (other < 0) other += rows;
                            if (row != other) continue;
                            if (j < i) { first = false; break; }
                            sum += static_cast<float>(values[j * width + col]);
                        }
                        if (first) {
                            const long long k = row * width + col;
                            out[k] = out0_type(static_cast<float>(out[k])
                                              + static_cast<float>(out0_type(sum)));
                        }
                    }
                    __syncthreads();
                }
            }
            cudaMemsetAsync(out0_p, 0, out0->size, 0);
            int width = in0->num / in1->num;
            dense_rows<<<(width + 31) / 32, dim3(32, 8)>>>(in0_p, in1_p, out0_p,
                in1->num, out0->num / width, width);
            """,
        )

    def grad(self, grad_output):
        return grad_output[self.ids], None, None


class _Embedding(jt.Function):
    def execute(self, weight, ids):
        self.ids = ids
        self.rows = int(weight.shape[0])
        return weight[ids]

    def grad(self, grad_output):
        return _DenseRows.apply(grad_output.bfloat16(), self.ids, self.rows), None


@optional_kernel("nn.embedding", "cuda", supports=_supports)
def embedding_cuda(ids, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse):
    return _Embedding.apply(weight, ids)
