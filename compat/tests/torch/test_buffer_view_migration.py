"""Module.to must not write a migrated buffer through its original view."""
import unittest

import torch


class TestBufferMove(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_buffer_view(self):
        for persistent in (True, False):
            with self.subTest(persistent=persistent):
                base = torch.tensor([1., 1.5, 2.], device="cpu")
                view = base[None, :, None, None]
                module = torch.nn.Module()
                module.register_buffer("scale", view, persistent=persistent)
                module.weight = torch.nn.Parameter(torch.ones(3, device="cpu"))
                weight = module.weight
                module.to("cuda")
                self.assertIs(module.weight, weight)
                self.assertTrue(module.weight.is_cuda)
                self.assertTrue(module.scale.is_cuda)
                self.assertFalse(view.is_cuda)
                self.assertEqual(tuple(module.scale.shape), (1, 3, 1, 1))
                self.assertTrue(torch.equal(module.scale.cpu(), view))
                self.assertEqual("scale" in module.state_dict(), persistent)
                saved = module.scale
                module.cpu()
                self.assertTrue(saved.is_cuda)
                self.assertFalse(module.scale.is_cuda)
                self.assertTrue(torch.equal(module.scale, view))
                self.assertIs(module.weight, weight)
