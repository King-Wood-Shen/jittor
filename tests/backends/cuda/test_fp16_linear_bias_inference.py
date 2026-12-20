"""The strict FP16 bias route must not leak into other precision policies."""
import importlib

import numpy as np
import pytest

pytestmark = pytest.mark.cuda


def test_strict_fp16_bias_inference(monkeypatch):
    import jittor as jt
    if not jt.has_cuda:
        pytest.skip("CUDA required")
    lt = importlib.import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
    generate = lt._source
    seen = []

    def capture(*args, **kwargs):
        source = generate(*args, **kwargs)
        seen.append("const bool native_bias = true" in source)
        return source

    monkeypatch.setattr(lt, "_source", capture)
    rng = np.random.RandomState(304)
    with jt.flag_scope(use_cuda=1, amp_reg=0, cuda_kernel_math="strict"), jt.no_grad():
        # Exact small integers keep the reference independent of summation order.
        values = [rng.randint(-2, 3, shape).astype("float16")
                  for shape in ((2, 8, 256), (256, 256), (256,))]
        x, w, b = [jt.array(v).float16().to_device(0) for v in values]
        for v in (x, w, b):
            v.sync()
        y = lt.lt_linear_cuda(x, w, b)
        assert y is not None and seen == [True]
        expected = values[0].astype("float32") @ values[1].astype("float32").T + values[2]
        np.testing.assert_array_equal(y.numpy(), expected)
        assert "const bool native_bias = false" in generate(16, 256, 256, "float16")
        for rows, dtype, bias in [(1, "float16", True), (16, "float16", False),
                                  (16, "float32", True)]:
            src = generate(rows, 256, 256, dtype, has_bias=bias, strict_fp16_bias=True)
            assert "const bool native_bias = false" in src
