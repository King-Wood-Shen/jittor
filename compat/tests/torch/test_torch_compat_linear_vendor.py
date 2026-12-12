"""CUDA BF16 linear policy: module/functional, leaf gradients and recomputation."""
import contextlib
import unittest

import numpy as np
import torch
import torch.utils.checkpoint
import jittor as jt
from _helpers import capability


def bf16(values):
    values = np.ascontiguousarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    return ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


@unittest.skipIf(not capability.check_accelerator('cuda', backend=jt).enabled,
                 'no usable CUDA in this build')
class TestLinearVendorCuda(unittest.TestCase):
    def setUp(self):
        self.old_policy = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        self.old_cuda = jt.flags.use_cuda
        jt.flags.use_cuda = 1
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        self.x = ((np.arange(4096).reshape(2, 16, 128) % 7 - 3) / 16).astype('float32')
        self.w = ((np.arange(64 * 128).reshape(64, 128) % 5 - 2) / 16).astype('float32')
        self.b = ((np.arange(64) % 3 - 1) / 16).astype('float32')

    def tearDown(self):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = self.old_policy
        jt.flags.use_cuda = self.old_cuda

    def array(self, tensor):
        return tensor.detach().cpu().float().numpy()

    def run_case(self, *, module, amp, shape, need_x, need_w, checkpoint=False):
        dtype = torch.float32 if amp else torch.bfloat16
        rows = int(np.prod(shape[:-1]))
        inputs = self.x.reshape(-1, 128)[:rows].reshape(shape)
        x = torch.tensor(inputs, device='cuda', dtype=dtype, requires_grad=need_x)
        w = torch.tensor(self.w, device='cuda', dtype=dtype, requires_grad=need_w)
        b = torch.tensor(self.b, device='cuda', dtype=dtype, requires_grad=True)
        if module:
            layer = torch.nn.Linear(128, 64, device='cuda', dtype=dtype)
            layer.weight = torch.nn.Parameter(w.detach(), requires_grad=need_w)
            layer.bias = torch.nn.Parameter(b.detach())
            w, b = layer.weight, layer.bias
            function = layer
        else:
            function = lambda value: torch.nn.functional.linear(value, w, b)
        observed = []

        def forward(value):
            with torch.autocast('cuda', dtype=torch.bfloat16) if amp else contextlib.nullcontext():
                output = function(value)
            observed.append(self.array(output).copy())
            return output

        if checkpoint:
            output = torch.utils.checkpoint.checkpoint(forward, x, use_reentrant=True)
        else:
            output = forward(x)
        self.assertEqual(output.dtype, torch.bfloat16)
        expected = bf16(inputs @ self.w.T + self.b)
        np.testing.assert_array_equal(self.array(output), expected)
        output.float().sum().backward()
        self.assertIsNotNone(b.grad)
        np.testing.assert_array_equal(self.array(b.grad), np.full((64,), rows, dtype=np.float32))
        if need_x:
            self.assertIsNotNone(x.grad)
            dx = np.broadcast_to(bf16(self.w.sum(0)), shape)
            np.testing.assert_array_equal(self.array(x.grad), dx)
        if need_w:
            self.assertIsNotNone(w.grad)
            dw = np.broadcast_to(bf16(inputs.reshape(-1, 128).sum(0)), (64, 128))
            np.testing.assert_array_equal(self.array(w.grad), dw)
        if checkpoint:
            self.assertGreaterEqual(len(observed), 2)
            for replay in observed:
                np.testing.assert_array_equal(replay, expected)
        self.assertEqual(int(jt.core.backend_fallback_count()), 0)

    def test_functional_module_forward_and_all_requested_leaf_gradients(self):
        for module in (False, True):
            for amp in (False, True):
                for shape in ((32, 128), (2, 16, 128), (1, 128)):
                    for need_x, need_w in ((True, True), (True, False), (False, True), (False, False)):
                        with self.subTest(module=module, amp=amp, shape=shape, need_x=need_x, need_w=need_w):
                            self.run_case(module=module, amp=amp, shape=shape, need_x=need_x, need_w=need_w)

    def test_checkpoint_forward_and_recompute_keep_identical_policy(self):
        for module in (False, True):
            for need_w in (False, True):
                with self.subTest(module=module, need_w=need_w):
                    self.run_case(module=module, amp=True, shape=(2, 16, 128),
                                  need_x=True, need_w=need_w, checkpoint=True)

    def test_policy_switch_and_restore_does_not_reuse_a_different_source(self):
        from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import lt_linear_vendor_cuda
        x = torch.tensor(self.x, device='cuda', dtype=torch.bfloat16)
        w = torch.tensor(self.w, device='cuda', dtype=torch.bfloat16)
        b = torch.tensor(self.b, device='cuda', dtype=torch.bfloat16)
        expected = bf16(self.x @ self.w.T + self.b)
        for policy in (True, False, (False, False), True):
            with self.subTest(policy=policy), torch.no_grad():
                output = lt_linear_vendor_cuda(x, w, b, reduction_policy=policy)
                self.assertIsNotNone(output)
                np.testing.assert_array_equal(self.array(output), expected)

    def test_module_replay_recaptures_when_reduction_policy_changes(self):
        from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import lt_linear_vendor_cuda
        layer = torch.nn.Linear(128, 64, device='cuda', dtype=torch.bfloat16)
        layer.weight = torch.nn.Parameter(torch.tensor(self.w, device='cuda', dtype=torch.bfloat16))
        layer.bias = torch.nn.Parameter(torch.tensor(self.b, device='cuda', dtype=torch.bfloat16))
        x = torch.tensor(self.x, device='cuda', dtype=torch.bfloat16)
        with torch.no_grad():
            replay = jt.graph_replay(layer, x, measure=False)
            for policy in (True, False, True):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = policy
                expected = self.array(lt_linear_vendor_cuda(x, layer.weight, layer.bias, reduction_policy=policy))
                before = replay.stats['captured']
                actual = replay(x)
                np.testing.assert_array_equal(self.array(actual), expected)
                if policy is False or before > 1:
                    self.assertGreater(replay.stats['captured'], before)
            self.assertGreaterEqual(replay.stats['captured'], 3)
