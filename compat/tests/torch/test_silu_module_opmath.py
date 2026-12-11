"""Published module calls must preserve the functional SiLU precision boundary."""
import os
import unittest

import numpy as np
import torch
import torch.nn.functional as F


class _ActivationParent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.activation = torch.nn.SiLU()

    def forward(self, value):
        return self.activation(value)


class TestSiluModuleOpmath(unittest.TestCase):
    def _check(self, dtype, training):
        device = os.environ.get('JITTOR_TEST_DEVICE', 'cpu')
        source = np.random.RandomState(72).uniform(-8, 8, (7, 257)).astype('float32')
        value = torch.tensor(source, dtype=dtype, device=device, requires_grad=training)
        model = _ActivationParent().to(device=device).train(training)
        # Publication happens on the first call. Subsequent calls may use native
        # module shortcuts; all must implement the same functional boundary.
        for _ in range(3):
            if training:
                expected_value = value.detach().clone().requires_grad_(True)
                expected = F.silu(expected_value)
                actual = model(value)
                actual.sum().backward()
                expected.sum().backward()
                self.assertIsNotNone(value.grad)
                self.assertTrue(torch.isfinite(value.grad).all().item())
                np.testing.assert_array_equal(value.grad.float().cpu().numpy(),
                                              expected_value.grad.float().cpu().numpy())
                value.grad = None
            else:
                with torch.inference_mode():
                    expected = F.silu(value)
                    actual = model(value)
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(str(actual.device), str(expected.device))
            np.testing.assert_array_equal(actual.detach().float().cpu().numpy(),
                                          expected.detach().float().cpu().numpy())

    def test_half_inference(self):
        self._check(torch.float16, False)

    def test_bfloat16_inference(self):
        self._check(torch.bfloat16, False)

    def test_float_inference(self):
        self._check(torch.float32, False)

    def test_half_training(self):
        self._check(torch.float16, True)

    def test_bfloat16_training(self):
        self._check(torch.bfloat16, True)

    def test_float_training(self):
        self._check(torch.float32, True)


if __name__ == '__main__':
    unittest.main()
