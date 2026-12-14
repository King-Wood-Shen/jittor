"""CUDA inference RMSNorm reduction and rounded-residual contracts."""
import base64
import json
from pathlib import Path
import unittest

import numpy as np
from _helpers import capability as _test_capability
import jittor as jt
from jittor.backends.cuda.kernels.nn import rms_norm_cuda as rms


def _fixture():
    path = Path(__file__).with_name('fixtures') / 'rms_norm_width128_bf16.json'
    data = json.loads(path.read_text())
    def decode(key):
        words = np.frombuffer(base64.b64decode(data[key]), dtype='<u2')
        return (words.astype(np.uint32) << 16).view(np.float32)
    return data, decode('input'), decode('weight'), decode('expected')


def _observed_source(source):
    # Add readonly scalar outputs without replacing the production reduction.
    signature = 'const in0_type* x, const in1_type* gamma, out0_type* y)'
    assert source.count(signature) == 1
    source = source.replace(signature, signature[:-1] +
                            ', out1_type* means, out2_type* inverses)')
    start = source.index('if (lane == 0)\n                inverse_rms = rsqrtf(')
    end = source.index(';', start) + 1
    assignment = source[start:end].split('inverse_rms = ', 1)[1]
    source = source[:start] + ('if (lane == 0) {\n                inverse_rms = ' +
                              assignment + '\n                means[row] = total / 128.0f;'
                              '\n                inverses[row] = inverse_rms;\n            }') + source[end:]
    launch = '(in0_p, in1_p, out0_p);'
    assert source.count(launch) == 1
    return source.replace(launch, '(in0_p, in1_p, out0_p, out1_p, out2_p);')


@unittest.skipUnless(
    _test_capability.check_accelerator('cuda', backend=jt).enabled
    and bool(getattr(jt.compiler, 'is_cuda', False))
    and not bool(getattr(jt.compiler, 'is_rocm', False))
    and not bool(getattr(jt.compiler, 'is_corex', False)), 'real CUDA required')
class TestRMSNormInferenceReduction(unittest.TestCase):
    def setUp(self):
        scope = jt.flag_scope(use_cuda=1)
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)

    def test_frozen_bfloat16_midpoint_and_observer(self):
        fixture, values, weight, expected = _fixture()
        x = jt.array(values.reshape(1, 128)).bfloat16()
        gamma = jt.array(weight).bfloat16()
        with jt.no_grad():
            contract = rms._rms_norm_contract(x, gamma, fixture['epsilon'])
            self.assertEqual(contract, (128, 128, 4, 1e-6))
            actual = rms._rms_norm_cuda(x, gamma, fixture['epsilon'])
            source = rms._rms_norm_source(*contract)
            observed = jt.code([x.shape, [1], [1]], [x.dtype, 'float32', 'float32'],
                               [x, gamma], cuda_src=_observed_source(source))
            got = actual.float32().numpy()
            seen, mean, inverse = [value.float32().numpy() for value in observed]
        np.testing.assert_array_equal(got, expected.reshape(1, 128))
        np.testing.assert_array_equal(seen, got)
        np.testing.assert_array_equal(mean, np.array([fixture['Native_mean']], np.float32))
        np.testing.assert_array_equal(inverse, np.array([fixture['Native_inverse']], np.float32))

    def test_fixed_seed_dtype_width_controls_and_fused_residual(self):
        rng = np.random.RandomState(513)
        for dtype, rtol in (('bfloat16', .016), ('float16', .001), ('float32', 1.3e-6)):
            for width in (128, 96):
                with self.subTest(dtype=dtype, width=width), jt.no_grad():
                    x = jt.array(rng.normal(0, .5, (2, 3, 4, width)).astype('float32')).cast(dtype)
                    gamma = jt.array(rng.uniform(.5, 1.5, width).astype('float32')).cast(dtype)
                    residual = jt.array(rng.normal(0, .25, x.shape).astype('float32')).cast(dtype)
                    actual = rms._rms_norm_cuda(x, gamma, 1e-6)
                    xf = x.float64().numpy()
                    wf = gamma.float64().numpy()
                    expected = xf / np.sqrt(np.mean(xf * xf, -1, keepdims=True) + 1e-6) * wf
                    np.testing.assert_allclose(actual.float64().numpy(), expected, rtol=rtol, atol=1e-5)
                    # The input-type residual sum precedes the shared plain tree.
                    summed = (x + residual).cast(dtype)
                    plain = rms._rms_norm_cuda(summed, gamma, 1e-6)
                    fused, carried = rms._fused_add_rms_norm_cuda(x, residual, gamma, 1e-6)
                    np.testing.assert_array_equal(carried.float32().numpy(), summed.float32().numpy())
                    np.testing.assert_array_equal(fused.float32().numpy(), plain.float32().numpy())

    def test_zero_and_nonfinite_rows(self):
        for dtype in ('bfloat16', 'float16', 'float32'):
            with self.subTest(dtype=dtype), jt.no_grad():
                values = np.zeros((3, 128), np.float32)
                values[1, 3] = np.nan
                values[2, 4] = np.inf
                x = jt.array(values).cast(dtype)
                got = rms._rms_norm_cuda(x, jt.ones(128).cast(dtype), 1e-6).float32().numpy()
                np.testing.assert_array_equal(got[0], np.zeros(128, np.float32))
                self.assertTrue(np.isnan(got[1]).all())
                self.assertTrue(np.isnan(got[2, 4]))
                np.testing.assert_array_equal(np.delete(got[2], 4), np.zeros(127, np.float32))


if __name__ == '__main__':
    unittest.main()
