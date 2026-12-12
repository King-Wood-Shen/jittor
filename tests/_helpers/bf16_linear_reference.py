"""Bounded dyadic BF16 GEMM/gradient/HVP references; NumPy only."""
import numpy as np
from _helpers.precision_reference import round_bfloat16 as _bf16


def _bf16_dot(a, b, denominator_a, denominator_b):
    # The bounded integer-grid products and every possible partial sum are
    # exactly representable in FP32. F64 computes that same exact accumulator;
    # the shared helper explicitly performs FP32 -> BF16 RNE at its output.
    ia = np.asarray(a, dtype=np.float64) * denominator_a
    ib = np.asarray(b, dtype=np.float64) * denominator_b
    np.testing.assert_array_equal(ia, np.rint(ia))
    np.testing.assert_array_equal(ib, np.rint(ib))
    assert np.max(np.abs(ia)) * np.max(np.abs(ib)) * ia.shape[-1] < 2**24
    exact = np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)
    np.testing.assert_array_equal(exact, exact.astype(np.float32).astype(np.float64))
    return _bf16(exact)

def _explicit_bf16_hvp(values, directions, mask):
    x, w = values
    vx, vw = directions
    flat = x.reshape(-1, x.shape[-1])
    vflat = vx.reshape(flat.shape)
    y = _bf16_dot(flat, w.T, 32, 32)
    g = _bf16(2 * y)  # FP32 square backward, then public BF16 output-cast adjoint.
    result = {'y': y.reshape(x.shape[:-1] + (w.shape[0],))}
    if mask[0]:
        result['gx'] = _bf16_dot(g, w, 512, 32).reshape(x.shape)
    if mask[1]:
        result['gw'] = _bf16_dot(g.T, flat, 512, 32)
    # BF16 dot-loss seeds are the original BF16 vx/vw. Each GEMM returns
    # BF16 before the autograd engine adds its contributions into dG.
    ux = _bf16_dot(vflat, w.T, 32, 32) if mask[0] else np.zeros_like(y)
    uw = _bf16_dot(flat, vw.T, 32, 32) if mask[1] else np.zeros_like(y)
    u = _bf16(ux + uw) if all(mask) else (ux if mask[0] else uw)
    tangent = _bf16(2 * u)
    if mask[0]:
        hx = _bf16_dot(tangent, w, 512, 32)
        if mask[1]:
            hx = _bf16(hx + _bf16_dot(g, vw, 512, 32))
        result['hx'] = hx.reshape(x.shape)
    if mask[1]:
        hw = _bf16_dot(tangent.T, flat, 512, 32)
        if mask[0]:
            hw = _bf16(hw + _bf16_dot(g.T, vflat, 512, 32))
        result['hw'] = hw
    return result
