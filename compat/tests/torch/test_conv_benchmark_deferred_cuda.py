"""Real Conv calls retain their owner's benchmark policy through lazy execution."""
import numpy as np
import pytest
import torch
import jittor as jt

from _helpers import capability
from _helpers.logs import find_log_with_re

pytestmark = pytest.mark.cuda
_POLICY_LOG = r"(cudnn_conv(?:3d)?(?:_backward_[xw])?) benchmark policy=(-?\d+) effective=([01])"
_LOG_PREFIX = ("cudnn_conv=100,cudnn_conv_backward_x=100,cudnn_conv_backward_w=100,"
               "cudnn_conv3d=100,cudnn_conv3d_backward_x=100,cudnn_conv3d_backward_w=100")


@pytest.fixture(autouse=True)
def cuda_policy():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("real CUDA device required")
    from jittor._runtime.backend_libraries import get_library
    cudnn = get_library("cudnn", load=True)
    if cudnn is None:
        pytest.skip("cuDNN library required")
    previous = (torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32,
                cudnn.get_benchmark(), jt.core._get_conv_benchmark_policy())
    fallback = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, auto_flush_ops=0, lazy_execution=1,
                       auto_graph_replay=0, amp_reg=0):
        try:
            torch.backends.cudnn.allow_tf32 = False
            cudnn.set_benchmark(-1)
            yield cudnn
            jt.sync_all(True)
        finally:
            torch.backends.cudnn.benchmark = previous[0]
            torch.backends.cudnn.allow_tf32 = previous[1]
            cudnn.set_benchmark(previous[2])
            jt.core._reset_conv_benchmark_policy(previous[3])
    assert jt.core.backend_fallback_count() == fallback


def _values():
    rng = np.random.RandomState(1811)
    # Dyadic operands keep the independent exact convolution representable
    # through the public half-precision storage boundaries.
    return (rng.randint(-2, 3, (1, 2, 7, 7)).astype(np.float32) / 8,
            rng.randint(-2, 3, (3, 2, 3, 3)).astype(np.float32) / 8,
            rng.randint(-2, 3, (3,)).astype(np.float32) / 16)


def _reference(x, weight, bias):
    result = np.zeros((x.shape[0], weight.shape[0], 5, 5), dtype=np.float64)
    for h in range(3):
        for w in range(3):
            result += np.einsum("nchw,oc->nohw", x[:, :, h:h + 5, w:w + 5].astype(np.float64),
                                weight[:, :, h, w].astype(np.float64))
    return result + bias[None, :, None, None]


def _tensor(value, dtype=torch.bfloat16, requires_grad=False):
    result = torch.tensor(value, device="cuda:0", dtype=dtype, requires_grad=requires_grad)
    result.sync()
    return result


def _host(value):
    assert value.device.type == "cuda"
    return value.detach().float().cpu().numpy().copy()


def _records(logs):
    records = [(name, int(policy), int(effective))
               for name, policy, effective in find_log_with_re(logs, _POLICY_LOG)]
    assert records, "no actual cuDNN policy execution was observed"
    return records


def test_pending_functional_and_native_owners_keep_distinct_policies(cuda_policy):
    x_np, w_np, b_np = _values()
    x, weight, bias = [_tensor(v) for v in (x_np, w_np, b_np)]
    # Finish every input before constructing pending graphs: sync can flush
    # all globally pending ops, not only the tensor whose sync was requested.
    native_inputs = [jt.array(v).bfloat16().sync() for v in (x_np, w_np, b_np)]
    with jt.log_capture_scope(log_silent=1, log_v=0, log_vprefix=_LOG_PREFIX) as logs:
        torch.backends.cudnn.benchmark = False
        frozen = torch.nn.functional.conv2d(x, weight, bias)
        torch.backends.cudnn.benchmark = True
        timed = torch.nn.functional.conv2d(x, weight, bias)
        # Native tensors follow the native global, not Torch's last setter.
        assert cuda_policy.get_benchmark() == -1
        with jt.no_grad():
            native = jt.nn.conv2d(*native_inputs)
        torch.backends.cudnn.benchmark = False
        # Request sync in reverse construction order. The global scheduler
        # remains free to execute the pending batch in its own physical order.
        actual = [_host(timed), native.float32().numpy().copy(), _host(frozen)]
        for value in actual:
            np.testing.assert_allclose(value, _reference(x_np, w_np, b_np), rtol=0, atol=0)
    records = _records(logs)
    assert ("cudnn_conv", 0, 0) in records
    assert ("cudnn_conv", 1, 1) in records
    assert any(name == "cudnn_conv" and policy == -1 for name, policy, _ in records)
    assert cuda_policy.get_benchmark() == -1


def test_module_first_and_warm_calls_capture_each_policy(cuda_policy):
    x_np, w_np, b_np = _values()
    layer = torch.nn.Conv2d(2, 3, 3, dtype=torch.bfloat16, device="cuda:0")
    with torch.no_grad():
        layer.weight.copy_(_tensor(w_np))
        layer.bias.copy_(_tensor(b_np))
        x = _tensor(x_np)
        torch.backends.cudnn.benchmark = False
        first = layer(x)
        first_values = _host(first)
        # First execution publishes the leaf and materializes the OHWI filter.
        warmed = layer(x)
        _host(warmed)
        torch.backends.cudnn.benchmark = True
        pending = layer(x)
        torch.backends.cudnn.benchmark = False
        with jt.log_capture_scope(log_silent=1, log_v=0, log_vprefix=_LOG_PREFIX) as logs:
            later_values = _host(pending)
    assert ("cudnn_conv", 1, 1) in _records(logs)
    np.testing.assert_array_equal(later_values, first_values)
    np.testing.assert_allclose(first_values, _reference(x_np, w_np, b_np), rtol=0, atol=0)
    assert cuda_policy.get_benchmark() == -1


@pytest.mark.parametrize("checkpoint", [False, True])
def test_cast_grad_and_checkpoint_use_the_forward_policy(cuda_policy, checkpoint):
    x_np, w_np, b_np = _values()
    layer = torch.nn.Conv2d(2, 3, 3, dtype=torch.float32, device="cuda:0")
    with torch.no_grad():
        layer.weight.copy_(_tensor(w_np, torch.float32))
        layer.bias.copy_(_tensor(b_np, torch.float32))
    x = _tensor(x_np, torch.float32, requires_grad=True)
    torch.backends.cudnn.benchmark = False
    with torch.autocast("cuda", dtype=torch.float16):
        if checkpoint:
            result = torch.utils.checkpoint.checkpoint(
                layer, x, use_reentrant=True, preserve_rng_state=False)
        else:
            result = layer(x)
    torch.backends.cudnn.benchmark = True
    with jt.log_capture_scope(log_silent=1, log_v=0, log_vprefix=_LOG_PREFIX) as logs:
        actual = _host(result)
        result.float().sum().backward()
        gx, gw = _host(x.grad), _host(layer.weight.grad)
    records = _records(logs)
    assert any(name.endswith("backward_x") for name, _, _ in records)
    assert any(name.endswith("backward_w") for name, _, _ in records)
    assert all(policy == 0 and effective == 0 for _, policy, effective in records), records
    expected_x = np.zeros_like(x_np)
    expected_w = np.zeros_like(w_np)
    for h in range(3):
        for w in range(3):
            expected_x[:, :, h:h + 5, w:w + 5] += w_np[:, :, h, w].sum(0)[None, :, None, None]
            expected_w[:, :, h, w] = x_np[:, :, h:h + 5, w:w + 5].sum((0, 2, 3))[None, :]
    np.testing.assert_array_equal(gx, expected_x)
    np.testing.assert_array_equal(gw, expected_w)
    np.testing.assert_array_equal(_host(layer.bias.grad), np.full((3,), 25, dtype=np.float32))
    np.testing.assert_allclose(actual, _reference(x_np, w_np, b_np), rtol=0, atol=0)
    assert torch.backends.cudnn.benchmark is True
    assert cuda_policy.get_benchmark() == -1


@pytest.mark.parametrize("family", ["conv1d", "conv_transpose1d", "conv3d", "conv_transpose3d"])
def test_dimensional_and_transpose_entry_points_capture_policy(cuda_policy, family):
    dimension = 3 if family.endswith("3d") else 1
    values = np.arange(2 * (3 ** dimension), dtype=np.float32).reshape((1, 2) + (3,) * dimension) / 16
    weights = np.full((2, 2) + (1,) * dimension, .25, dtype=np.float32)
    x, weight = _tensor(values, torch.float32), _tensor(weights, torch.float32)
    torch.backends.cudnn.benchmark = False
    output = getattr(torch.nn.functional, family)(x, weight)
    torch.backends.cudnn.benchmark = True
    with jt.log_capture_scope(log_silent=1, log_v=0, log_vprefix=_LOG_PREFIX) as logs:
        actual = _host(output)
    assert all(policy == 0 and effective == 0 for _, policy, effective in _records(logs))
    # A 1x1 unit-stride product has the same independent pointwise answer in
    # ordinary and transposed convolution; no framework oracle is reused.
    expected = np.repeat(values.sum(axis=1, keepdims=True) * .25, 2, axis=1)
    np.testing.assert_array_equal(actual, expected)
    assert cuda_policy.get_benchmark() == -1
