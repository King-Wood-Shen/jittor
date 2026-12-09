"""Storage-precision reference operations shared by numerical regressions."""
import numpy as np


def round_bfloat16(value):
    """Round FP32 finite values to BF16 RNE, represented losslessly as FP32.

    FP64 input is first cast to FP32; this helper does not claim direct
    FP64-to-BF16 rounding.
    """
    value = np.asarray(value, dtype=np.float32)
    bits = value.view(np.uint32)
    rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)
