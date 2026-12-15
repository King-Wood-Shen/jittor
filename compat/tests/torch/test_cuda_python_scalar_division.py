"""CUDA Python scalar division rounding and constant-gradient regression.

Forward bits captured from genuine Torch 2.13.0+cu130/cf30153c4c13 on sm89.
The gradient reference is the analytic derivative 1/scalar, rounded to the leaf
precision, using the independently captured forward value for a numerator of 1.
CPU's scalar operation retains its existing, separate rounding contract.
"""
import math
import numpy as np
import pytest
import torch
from _helpers.device_types import instantiate_device_type_tests

VALUES = [2, 14, 30, 46, 62, 94]
FORWARD_BITS = {'float32': {'96': [1017817771, 1041585494, 1050673152, 1056265558, 1059411286, 1065003691], '3': [1059760811, 1083528534, 1092616192, 1098208598, 1101354326, 1106946731], 'pi': [1059256707, 1083087443, 1092143595, 1097483948, 1100865975, 1106206328]}, 'float64': {'96': [4581662020911584597, 4594422219855801002, 4599301119452119040, 4602303519203699370, 4603992369063963306, 4606994768815543637], '3': [4604180019048437077, 4616940217992653482, 4621819117588971520, 4624821517340551850, 4626510367200815786, 4629512766952396117], 'pi': [4603909380684499075, 4616703409424207731, 4621565394122779643, 4624432474692390972, 4626248186285750847, 4629115266855362176]}}
DERIVATIVE_BITS = {'float32': {'96': 1009429163, '3': 1051372203, 'pi': 1050868099}, 'float64': {'96': 4577158421284214101, '3': 4599676419421066581, 'pi': 4599405781057128579}, 'float16': {'96': 8533, '3': 13653, 'pi': 13592}, 'bfloat16': {'96': 15403, '3': 16043, 'pi': 16035}}


def divisions():
    result = [('operator', lambda value, scalar: value / scalar), ('torch.div', torch.div)]
    if hasattr(torch, '_torch_compat_install_context'):
        from jittor.compat.torch.installers.tensor.method_api import _true_division
        result.append(('Python fallback', lambda value, scalar: _true_division(value, scalar, '__truediv__')))
    return result


def bits_as_float(bits, dtype):
    if dtype == 'bfloat16':
        return (np.asarray(bits, dtype='<u4') << 16).view('<f4')
    suffix = {'float16': '2', 'float32': '4', 'float64': '8'}[dtype]
    return np.asarray(bits, dtype='<u'+suffix).view('<f'+suffix)


class TestCudaPythonScalarDivision:
    def test_actual_native_scalar_forward_bits(self, device):
        if torch.device(device).type != 'cuda':
            pytest.skip('CUDA CPU-scalar divisor rounding contract')
        for dtype in ('float32', 'float64'):
            value = torch.tensor(VALUES, dtype=getattr(torch, dtype), device=device)
            for label, scalar in [('96', 96), ('3', 3), ('pi', math.pi)]:
                for spelling in [scalar, float(scalar)]:
                    for api, divide in divisions():
                        result = divide(value, spelling)
                        assert result.dtype == value.dtype and result.device == value.device, api
                        assert not result.requires_grad, api
                        actual = result.detach().cpu().numpy()
                        unsigned = '<u4' if dtype == 'float32' else '<u8'
                        np.testing.assert_array_equal(actual.view(unsigned),
                                                      np.asarray(FORWARD_BITS[dtype][label], dtype=unsigned), err_msg=api)

    def test_constant_is_stopped_and_gradient_keeps_leaf_precision(self, device):
        if torch.device(device).type != 'cuda':
            pytest.skip('CUDA CPU-scalar divisor gradient contract')
        for dtype in ('float32', 'float64', 'float16', 'bfloat16'):
            for label, scalar in [('96', 96), ('3', 3), ('pi', math.pi)]:
                for api, divide in divisions():
                    leaf = torch.ones(3, dtype=getattr(torch, dtype), device=device, requires_grad=True)
                    result = divide(leaf, scalar)
                    assert result.dtype == leaf.dtype and result.device == leaf.device, api
                    result.sum().backward()
                    assert leaf.grad.dtype == leaf.dtype and leaf.grad.device == leaf.device, api
                    actual = leaf.grad.detach().cpu().numpy() if dtype == 'float64' else leaf.grad.detach().float().cpu().numpy()
                    expected = bits_as_float([DERIVATIVE_BITS[dtype][label]] * 3, dtype)
                    np.testing.assert_array_equal(actual, expected, err_msg=api)


instantiate_device_type_tests(TestCudaPythonScalarDivision, globals())
