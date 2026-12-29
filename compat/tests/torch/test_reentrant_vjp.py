import unittest
import torch


class Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, fn):
        ctx.fn = fn
        ctx.save_for_backward(x)
        return fn(x)

    @staticmethod
    def backward(ctx, gradient):
        original, = ctx.saved_tensors
        with torch.enable_grad():
            x = original.detach().requires_grad_(True)
            output = ctx.fn(x)
        torch.autograd.backward(output, gradient)
        return x.grad, None


class TestReentrantVJP(unittest.TestCase):
    def test_seed_in_no_grad(self):
        x = torch.tensor([2., 3.], requires_grad=True)
        output = x * x
        with torch.no_grad():
            output.backward(torch.tensor([3., -2.]))
            self.assertFalse(torch.is_grad_enabled())
        self.assertTrue(torch.equal(x.grad, torch.tensor([12., -12.])))
        self.assertFalse(x.grad.requires_grad)

    def test_replay_accumulation(self):
        x = torch.tensor([2., 3.], requires_grad=True)
        w = torch.nn.Parameter(torch.tensor([4., 5.]))
        optimizer = torch.optim.AdamW([w], lr=0.01)
        for count in (1, 2):
            output = Replay.apply(x, lambda t: t * w)
            output.backward(torch.tensor([3., -2.]))
            self.assertTrue(torch.equal(x.grad, torch.tensor([12., -10.]) * count))
            self.assertTrue(torch.equal(w.grad, torch.tensor([6., -6.]) * count))
            self.assertTrue(torch.is_grad_enabled())
        optimizer.step()
        self.assertEqual(len(optimizer.state), 1)
