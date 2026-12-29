"""CUDA state exposed to reentrant checkpoint implementations."""
import unittest
from unittest.mock import patch

import torch


class TestCudaCheckpointFlag(unittest.TestCase):
    def test_dynamic_flag(self):
        with patch.object(torch.cuda, 'is_initialized', side_effect=[False, True, False]):
            self.assertIs(torch.cuda._initialized, False)
            self.assertIs(torch.cuda._initialized, True)
            self.assertIs(torch.cuda._initialized, False)
        self.assertIs(torch.cuda._initialized, torch.cuda.is_initialized())

    def test_missing_attribute(self):
        with self.assertRaises(AttributeError):
            getattr(torch.cuda, '_not_a_cuda_flag')

    def test_no_stale_state_after_error(self):
        before = torch.cuda.is_initialized()
        with self.assertRaisesRegex(RuntimeError, 'abort'):
            with patch.object(torch.cuda, 'is_initialized', return_value=not before):
                self.assertIs(torch.cuda._initialized, not before)
                raise RuntimeError('abort')
        self.assertIs(torch.cuda._initialized, before)
