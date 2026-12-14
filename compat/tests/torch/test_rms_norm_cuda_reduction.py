"""The Torch module shortcut and CUDA provider share width-128 reduction."""
import base64
import json
from pathlib import Path
import unittest

import numpy as np
import torch
import jittor as jt
from jittor.backends.cuda.kernels.nn.rms_norm_cuda import _rms_norm_cuda


@unittest.skipUnless(torch.cuda.is_available() and bool(getattr(jt.compiler, 'is_cuda', False))
                     and not bool(getattr(jt.compiler, 'is_rocm', False))
                     and not bool(getattr(jt.compiler, 'is_corex', False)), 'real CUDA required')
class TestRMSNormCUDAWidth128(unittest.TestCase):
    def test_module_shortcut_matches_frozen_native_and_provider(self):
        fixture_path = Path(__file__).resolve().parents[3] / 'tests/backends/cuda/fixtures/rms_norm_width128_bf16.json'
        fixture = json.loads(fixture_path.read_text())
        def decode(key):
            bits = np.frombuffer(base64.b64decode(fixture[key]), dtype='<u2')
            return (bits.astype(np.uint32) << 16).view(np.float32)
        class FixtureRMSNorm(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(decode('weight'), device='cuda', dtype=torch.bfloat16))
                self.variance_epsilon = fixture['epsilon']
            def forward(self, value):
                raise AssertionError('standard RMSNorm missed native module shortcut')
        norm = FixtureRMSNorm().eval()
        values = torch.tensor(decode('input').reshape(1, 128), device='cuda', dtype=torch.bfloat16)
        with jt.runtime.scope(auto_graph_replay=0), torch.inference_mode():
            direct = _rms_norm_cuda(values, norm.weight, norm.variance_epsilon)
            self.assertIsNotNone(direct)
            for _ in range(2):
                output = torch.nn.Sequential(norm)(values)
                self.assertEqual(str(output.device), 'cuda:0')
                np.testing.assert_array_equal(output.float().cpu().numpy(), decode('expected').reshape(1, 128))
                np.testing.assert_array_equal(output.float().cpu().numpy(), direct.float32().numpy())


if __name__ == '__main__':
    unittest.main()
