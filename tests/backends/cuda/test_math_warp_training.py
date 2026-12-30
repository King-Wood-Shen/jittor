"""Short math-attention rows use a warp both on forward and recompute."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import jittor as jt
from _helpers import capability


@unittest.skipIf(not capability.check_accelerator("cuda", backend=jt).enabled, "No CUDA")
class TestMathWarpTraining(unittest.TestCase):
    def test_forward_and_vjp(self):
        from jittor._runtime import forbid_backend_fallbacks
        from jittor.nn.functional.attention import _attention_probabilities

        rng = np.random.default_rng(123)
        with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks(), patch.dict(
            os.environ, {"JITTOR_TORCH_MATH_WARP_SOFTMAX": "1"}
        ):
            for width in (32, 65, 318, 1024):
                with self.subTest(width=width):
                    keys = rng.standard_normal((1, 1, width, 1)).astype("float32")
                    seed = rng.standard_normal((1, 1, 2, width)).astype("float32")
                    mask = np.zeros_like(seed)
                    mask[..., 1, :] = -np.inf
                    k = jt.array(keys)
                    p = _attention_probabilities(
                        jt.ones((1, 1, 2, 1)), k, jt.array(mask), False, 1.,
                        math_training=True,
                    )
                    dk = jt.grad((p * jt.array(seed)).sum(), k)
                    value = keys.ravel().astype("float64")
                    ref = np.exp(value - value.max())
                    ref /= ref.sum()
                    g = seed[0, 0, 0].astype("float64")
                    np.testing.assert_array_equal(p.numpy()[0, 0, 1], np.zeros(width))
                    np.testing.assert_allclose(p.numpy()[0, 0, 0], ref, rtol=2e-6, atol=1e-7)
                    np.testing.assert_allclose(dk.numpy().ravel(), ref * (g - ref @ g),
                                               rtol=3e-6, atol=1e-7)
