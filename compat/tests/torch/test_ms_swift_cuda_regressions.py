"""Focused eager CUDA contracts used by MS-Swift's InternVL and ARC-c paths.

These tests check the public compatibility APIs.  They do not claim that
TorchScript compilation or a complete downstream model is covered.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


def _cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("requires a real CUDA device")
    assert torch.cuda.device_count() >= 1
    return "cuda:0"


def test_overload_method_keeps_eager_callable_identity():
    def method(value):
        return value + 1

    decorated = torch.jit._overload_method(method)
    assert decorated is method
    assert callable(decorated)
    assert decorated(3) == 4


def test_checkpoint_nested_cuda_rng_save_advance_restore():
    device = _cuda_device()
    from torch.utils.checkpoint import get_device_states, set_device_states

    torch.manual_seed(9127)
    nested = {"outer": [torch.ones(2, device="cpu"),
                        {"inner": torch.ones(2, device=device)}]}
    cpu_only = {"values": [torch.ones(2, device="cpu")]}
    assert get_device_states(cpu_only) == ([], [])
    devices, states = get_device_states(nested)
    assert devices == [0] and len(states) == 1
    before = torch.cuda.get_rng_state(0).cpu().numpy().copy()
    expected = torch.rand(64, device=device).cpu().numpy().copy()
    advanced = torch.rand(64, device=device).cpu().numpy().copy()
    assert not np.array_equal(expected, advanced)
    assert not np.array_equal(before, torch.cuda.get_rng_state(0).cpu().numpy())
    set_device_states(devices, states, device_type="cuda")
    np.testing.assert_array_equal(torch.rand(64, device=device).cpu().numpy(), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("explicit", [False, True])
def test_conv2d_construction_dtype_and_cuda_output(dtype, explicit):
    device = _cuda_device()
    previous = torch.get_default_dtype()
    try:
        default = (torch.float32 if dtype == torch.bfloat16 else torch.bfloat16)
        torch.set_default_dtype(default if explicit else dtype)
        kwargs = {"device": device}
        if explicit:
            kwargs["dtype"] = dtype
        layer = torch.nn.Conv2d(1, 1, 1, bias=True, **kwargs)
        assert layer.weight.device.type == "cuda"
        assert layer.bias.device.type == "cuda"
        assert layer.weight.dtype == dtype and layer.bias.dtype == dtype
        with torch.no_grad():
            layer.weight.fill_(2)
            layer.bias.fill_(1)
        value = torch.ones((1, 1, 2, 2), device=device, dtype=dtype)
        output = layer(value)
        assert output.device.type == "cuda" and output.dtype == dtype
        np.testing.assert_array_equal(output.float().cpu().numpy(),
                                      np.full((1, 1, 2, 2), 3, dtype=np.float32))
    finally:
        torch.set_default_dtype(previous)


def _dense_flash_stub():
    path = Path(__file__).resolve().parents[2] / "shim/resources/stubs/flash_attn/__init__.py"
    spec = importlib.util.spec_from_file_location("ms_swift_dense_flash_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # This gate exercises the published math fallback; native fused kernels
    # have their own backend tests and are not silently substituted here.
    module._native_function = lambda name: None
    return module


def _numpy_gqa_reference(q, k, v, causal):
    repeats = q.shape[2] // k.shape[2]
    k = np.repeat(k, repeats, axis=2)
    v = np.repeat(v, repeats, axis=2)
    scores = np.einsum("blhd,bshd->bhls", q.astype(np.float64),
                       k.astype(np.float64)) / np.sqrt(q.shape[-1])
    if causal:
        mask = np.triu(np.ones(scores.shape[-2:], dtype=bool), 1)
        scores[..., mask] = -np.inf
    scores -= scores.max(axis=-1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    return np.einsum("bhls,bshd->blhd", probabilities, v.astype(np.float64))


@pytest.mark.parametrize("query_heads,kv_heads", [(16, 8), (16, 16), (8, 1)])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-4, 1e-4),
                                            (torch.bfloat16, 3e-2, 3e-2)])
def test_dense_gqa_cuda_matches_independent_reference_and_rejects_controls(
        query_heads, kv_heads, causal, dtype, atol, rtol):
    device = _cuda_device()
    random = np.random.RandomState(1307 + query_heads + kv_heads + int(causal))
    shape_q = (1, 5, query_heads, 16)
    shape_kv = (1, 5, kv_heads, 16)
    q, k, v = [random.standard_normal(shape).astype(np.float32)
               for shape in (shape_q, shape_kv, shape_kv)]
    stub = _dense_flash_stub()
    tensors = [torch.tensor(value, device=device, dtype=dtype) for value in (q, k, v)]
    result = stub.flash_attn_func(*tensors, causal=causal)
    assert result.device.type == "cuda" and result.dtype == dtype
    observed = result.float().cpu().numpy()
    reference = _numpy_gqa_reference(q, k, v, causal).astype(np.float32)
    np.testing.assert_allclose(observed, reference, atol=atol, rtol=rtol)
    # The same acceptance threshold must reject plausible broken outputs.
    assert not np.allclose(np.zeros_like(reference), reference, atol=atol, rtol=rtol)
    if kv_heads > 1:
        wrong_group = _numpy_gqa_reference(q, np.roll(k, 1, axis=2), v, causal)
        assert not np.allclose(wrong_group, reference, atol=atol, rtol=rtol)
    wrong_head = np.roll(reference, 1, axis=2)
    assert not np.allclose(wrong_head, reference, atol=atol, rtol=rtol)


def test_dense_gqa_rejects_nonintegral_head_group_on_cuda():
    device = _cuda_device()
    stub = _dense_flash_stub()
    q = torch.ones((1, 2, 10, 16), device=device)
    k = torch.ones((1, 2, 8, 16), device=device)
    with pytest.raises(ValueError, match="integer multiple"):
        stub.flash_attn_func(q, k, k)
