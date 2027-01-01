"""Torch-owned CUDA dropout selection; native jittor.nn stays independent."""
import math
import os
import struct

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime.dispatch import dispatch_context
from jittor.nn.functional.dropout import dropout as native_dropout
from ...context import get_install_context
from ...frontend import tensor_frontend


def _physical_dtype(value):
    descriptor = getattr(type(value), "_frontend_native_dtype", None)
    raw = (descriptor.__get__(value, type(value)) if descriptor is not None
           else jt.Var.dtype.__get__(value, type(value)))
    return dtype_name(raw)


def _float32(value):
    return struct.unpack("=f", struct.pack("=f", value))[0]


def dropout(input, p=0.5, training=True, inplace=False):
    """Use shared-owner Philox for F32 and opt-in aligned FP16 CUDA inputs.

    This selects a dropout protocol, not a replacement for the whole CUDA RNG
    API. Dropout spans are reserved in call order; legacy random draws retain
    their existing materialization-order semantics and share the state cursor.
    Unsupported layouts/dtypes retain their
    existing native distribution without a PyTorch bitwise-parity guarantee.
    """
    p = float(p)
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("dropout probability must be between zero and one")
    if inplace:
        raise NotImplementedError("Torch dropout does not implement inplace=True")
    if not training or p == 0.0 or input.numel() == 0:
        return input
    context = get_install_context(jt)
    with tensor_frontend(context.state["Var"], like=input, default_placement=False):
        dtype = _physical_dtype(input)
        half8 = (dtype == "float16" and input.numel() % 8 == 0
                 and os.environ.get("JITTOR_TORCH_FP16_DROPOUT_VEC8") == "1")
        if (p == 1.0 or (dtype != "float32" and not half8)
                or dispatch_context(input).backend != "cuda"
                or not input._storage_is_contiguous()):
            return native_dropout(input, p, training=training)
        # Materialize only the opt-in half path to check the actual view address
        # before reserving a Philox span. Unaligned views keep native behavior.
        if half8 and int(input.device_raw_ptr) % 16:
            return native_dropout(input, p, training=training)
        # The existing device guard selects the input's real shared owner.
        # The op reserves at construction, independently of later read order.
        with context.target_namespace.cuda.device(dispatch_context(input).device_id):
            keep = get_library_ops("curand", load=True).curand_dropout_keep(input, p)
        keep = keep.stop_grad().stop_fuse()
        probability = _float32(1.0-p)
        scale = _float32(1.0/probability)
        factor = (keep.cast("float32") * scale).stop_grad()
        if half8:
            return (input.cast("float32") * factor).cast("float16")
        return input * factor


def module_execute(self, input):
    return dropout(input, p=self.p, training=self.is_train,
                   inplace=getattr(self, "inplace", False))
