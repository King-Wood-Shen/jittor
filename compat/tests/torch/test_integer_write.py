"""Integer-index writes from views with redundant singleton axes."""
import unittest

import torch


class IntegerWrite(unittest.TestCase):
    def test_paged_storage(self):
        with torch.no_grad():
            for batch in (1, 2):
                page = torch.zeros((4, 2, batch, 2, 4))
                k, v = page[:, 0], page[:, 1]
                x = torch.arange(batch * 8, dtype=torch.float32).reshape(batch, 2, 1, 4) + 1
                k[2] = x.permute(2, 0, 1, 3)
                v[-2] = (-x).permute(2, 0, 1, 3)
                self.assertEqual(page[2, 0].tolist(), x[:, :, 0].tolist())
                self.assertEqual(page[2, 1].tolist(), (-x[:, :, 0]).tolist())
                self.assertEqual(page[:2].abs().sum().item(), 0)
                self.assertEqual(page[3].abs().sum().item(), 0)

    def test_excess_axes(self):
        a = torch.zeros((2, 2))
        a[0] = torch.tensor([[[1., 2.]]])
        self.assertEqual(a.tolist(), [[1., 2.], [0., 0.]])
        with self.assertRaises(RuntimeError):
            a[1] = torch.ones((2, 2))
