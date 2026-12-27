"""Opt-in dense FP32 gradients for short embedding lookups."""
import os

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.dispatch import register_kernel


def _supports(ids, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse):
    return (os.environ.get("JITTOR_TORCH_ORDERED_EMBEDDING") == "1"
            and not jt.flags.no_grad and not weight.is_stop_grad()
            and max_norm is None and not scale_grad_by_freq and not sparse
            and len(weight.shape) == 2 and weight.shape[1] > 0
            and dtype_name(weight.dtype) == "float32" and 0 < ids.numel() <= 256
            and dtype_name(ids.dtype) in ("int32", "int64")
            and (padding_idx is None or 0 <= padding_idx < weight.shape[0]))


class _OrderedLookup(jt.Function):
    def execute(self, ids, weight, pad):
        self.ids = ids.contiguous()
        self.shape = tuple(weight.shape)
        self.pad = pad
        return weight[ids]

    def grad(self, dy):
        # Each thread owns one column, so writes from two groups cannot race.
        # A group adds matching rows first and rounds before joining earlier groups.
        width = int(self.shape[1])
        source = r"""
        __global__ static void ordered_rows(const in0_type* ids, const float* dy,
                                             float* dw, int n, int width, int rows, int pad) {
            int col = blockIdx.x * blockDim.x + threadIdx.x;
            if (col >= width) return;
            for (int start = 0; start < n; start += 32) {
                unsigned pending = 0xffffffffu;
                for (int i = start; i < n && i < start + 32; ++i) {
                    if (!(pending & (1u << (i - start)))) continue;
                    long long row = ids[i];
                    if (row < 0 || row >= rows || row == pad) continue;
                    float value = dy[i * width + col];
                    for (int j = i + 1; j < n && j < start + 32; ++j) {
                        if (ids[j] == row) {
                            value = __fadd_rn(value, dy[j * width + col]);
                            pending &= ~(1u << (j - start));
                        }
                    }
                    auto offset = row * width + col;
                    dw[offset] = __fadd_rn(dw[offset], value);
                }
            }
        }
        cudaMemsetAsync(out0_p, 0, out0->size, cudaStreamPerThread);
        ordered_rows<<<(WIDTH+127)/128,128,0,cudaStreamPerThread>>>(
            in0_p, in1_p, out0_p, in0->num, WIDTH, out0->shape[0], PAD);
        """.replace("WIDTH", str(width)).replace("PAD", str(self.pad))
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            dw = jt.code(self.shape, "float32", [self.ids, dy.float32().contiguous()],
                         cuda_src=source)
        return None, dw, None


def _lookup(ids, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse):
    return _OrderedLookup.apply(ids, weight, -1 if padding_idx is None else int(padding_idx))


register_kernel("nn.embedding", "cuda", _lookup, supports=_supports)
