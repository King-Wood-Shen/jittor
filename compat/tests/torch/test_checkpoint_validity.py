"""Reentrant checkpoint validity follows the active backward graph task."""
import unittest

import torch


class TestCheckpointValidity(unittest.TestCase):
    def test_backward_modes(self):
        valid = torch.autograd._is_checkpoint_valid
        events = []

        class Observe(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x * 2

            @staticmethod
            def backward(ctx, g):
                events.append(valid())
                return 2 * g

        x = torch.tensor(1., requires_grad=True)
        Observe.apply(x).backward()
        self.assertEqual(x.grad.item(), 2.)
        torch.autograd.grad(Observe.apply(x), x)
        torch.autograd.backward(Observe.apply(x), inputs=(x,))
        self.assertEqual(events, [True, False, False])
        self.assertTrue(valid())

    def test_nested_failure(self):
        from jittor.compat.torch.autograd import _backward_callbacks
        valid = torch.autograd._is_checkpoint_valid
        self.assertTrue(valid())
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with _backward_callbacks(checkpoint_valid=False):
                with _backward_callbacks():
                    self.assertFalse(valid())
                    raise RuntimeError("stop")
        self.assertTrue(valid())
