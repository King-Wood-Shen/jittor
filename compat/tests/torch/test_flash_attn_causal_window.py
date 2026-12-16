"""FA2 >=2.1 bottom-right causal/window contracts at the public boundary.

The fallback is selected explicitly: these are not fused-native kernel tests.
Expected outputs use independent float64 NumPy attention with scalar key
selection, never the compatibility SDPA being tested.
"""
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers import capability


@pytest.fixture
def facade():
    path = Path(__file__).resolve().parents[2] / "shim/resources/stubs/flash_attn/__init__.py"
    spec = importlib.util.spec_from_file_location("flash_causal_window_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=[("cpu", torch.float32), ("cuda", torch.float32),
                        ("cuda", torch.bfloat16)], ids=["cpu-f32", "cuda-f32", "cuda-bf16"])
def placement(request):
    device, dtype = request.param
    if device == "cuda" and not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("requires CUDA")
    with jt.flag_scope(use_cuda=int(device == "cuda"), backend_fallback="error"):
        before = jt.core.backend_fallback_count()
        yield device, dtype
        jt.sync_all()
        assert jt.core.backend_fallback_count() == before


def inputs(lq, lk, heads=4, kv_heads=2, width=8, offset=0):
    random = np.random.RandomState(61210 + lq + lk + offset)
    # Binary fractions survive conversion to BF16 exactly; Q/K are nonzero.
    return [random.randint(-31, 32, size=shape).astype(np.float32) / 32
            for shape in ((1, lq, heads, width), (1, lk, kv_heads, width),
                          (1, lk, kv_heads, width))]


def reference(q, k, v, causal, window, scale):
    """Choose legal keys per row before softmax: empty rows remain zero."""
    out = np.zeros(q.shape[:-1] + (v.shape[-1],), dtype=np.float64)
    left, right = window
    for batch in range(q.shape[0]):
        for row in range(q.shape[1]):
            center = row + k.shape[1] - q.shape[1]
            selected = [col for col in range(k.shape[1])
                        if (not causal or col <= center)
                        and (left < 0 or col >= center - left)
                        and (right < 0 or col <= center + right)]
            if not selected:
                continue
            for head in range(q.shape[2]):
                kv = head // (q.shape[2] // k.shape[2])
                scores = np.array([np.dot(q[batch, row, head].astype(np.float64),
                                         k[batch, col, kv].astype(np.float64)) * scale
                                   for col in selected])
                weights = np.exp(scores - scores.max())
                weights /= weights.sum()
                out[batch, row, head] = sum(
                    prob * v[batch, col, kv].astype(np.float64)
                    for prob, col in zip(weights, selected))
    return out


def check(result, expected, tensors, original, placement):
    device, dtype = placement
    assert result.device.type == device and result.dtype == dtype
    jt.sync_all()
    observed = result.detach().float().cpu().numpy()
    assert np.isfinite(observed).all()
    tol = .01 if dtype == torch.bfloat16 else 2e-5
    np.testing.assert_allclose(observed, expected, atol=tol, rtol=tol)
    zero_rows = np.all(expected == 0, axis=-1)
    np.testing.assert_array_equal(observed[zero_rows], np.zeros_like(observed[zero_rows]))
    # Read inputs only after output synchronization: lazy mutation must be seen.
    for tensor, array in zip(tensors, original):
        np.testing.assert_array_equal(tensor.detach().float().cpu().numpy(), array)


@pytest.mark.parametrize("lq,lk", [(1, 52), (2, 52), (3, 2), (2, 2)])
@pytest.mark.parametrize("causal,window", [(True, (-1, -1)), (False, (2, 1)),
                                           (True, (1, 3)), (False, (-1, 0)),
                                           (False, (0, -1))])
def test_dense_bottom_right_window(facade, monkeypatch, placement, lq, lk, causal, window):
    monkeypatch.setattr(facade, "_native_function", lambda name: None)
    arrays = inputs(lq, lk)
    tensors = [torch.tensor(a, device=placement[0], dtype=placement[1]) for a in arrays]
    with torch.no_grad():
        result = facade.flash_attn_func(*tensors, softmax_scale=.375,
                                       causal=causal, window_size=window)
    check(result, reference(*arrays, causal, window, .375), tensors, arrays, placement)


@pytest.mark.parametrize("heads,kv_heads,width,lq,lk", [
    (28, 4, 128, 1, 52), (28, 4, 128, 2, 52),
    (28, 4, 128, 3, 2), (14, 2, 64, 1, 52)])
def test_model_head_shapes_nonzero_qk(facade, monkeypatch, placement,
                                      heads, kv_heads, width, lq, lk):
    monkeypatch.setattr(facade, "_native_function", lambda name: None)
    arrays = inputs(lq, lk, heads=heads, kv_heads=kv_heads, width=width)
    tensors = [torch.tensor(a, device=placement[0], dtype=placement[1]) for a in arrays]
    with torch.no_grad():
        result = facade.flash_attn_func(*tensors, causal=True)
    check(result, reference(*arrays, True, (-1, -1), width ** -.5),
          tensors, arrays, placement)


@pytest.mark.parametrize("entry", ["dense", "dense_kv", "varlen", "varlen_kv"])
@pytest.mark.parametrize("causal,window", [(True, (-1, -1)), (False, (2, 0)), (True, (1, 2))])
def test_packed_segments_and_rectangular_entries(facade, monkeypatch, placement, entry, causal, window):
    monkeypatch.setattr(facade, "_native_function", lambda name: None)
    # Distinct V offsets make leakage from a neighbouring segment observable.
    first, second = inputs(1, 52), inputs(3, 2, offset=9)
    second[2] += 4
    if entry.startswith("dense"):
        arrays = second
    else:
        arrays = [np.concatenate((a[0], b[0]), axis=0) for a, b in zip(first, second)]
    tensors = [torch.tensor(a, device=placement[0], dtype=placement[1]) for a in arrays]
    q, k, v = tensors
    kwargs = dict(causal=causal, window_size=window, softmax_scale=.375)
    with torch.no_grad():
        if entry == "dense":
            result = facade.flash_attn_func(q, k, v, **kwargs)
        elif entry == "dense_kv":
            result = facade.flash_attn_kvpacked_func(q, torch.stack((k, v), dim=2), **kwargs)
        else:
            cuq = torch.tensor([0, 1, 4], device=placement[0], dtype=torch.int32)
            cuk = torch.tensor([0, 52, 54], device=placement[0], dtype=torch.int32)
            if entry == "varlen":
                result = facade.flash_attn_varlen_func(q, k, v, cuq, cuk, 3, 52, **kwargs)
            else:
                result = facade.flash_attn_varlen_kvpacked_func(
                    q, torch.stack((k, v), dim=1), cuq, cuk, 3, 52, **kwargs)
    if entry.startswith("dense"):
        expected = reference(*arrays, causal, window, .375)
    else:
        expected = np.concatenate([reference(*part, causal, window, .375)[0]
                                   for part in (first, second)], axis=0)
    check(result, expected, tensors, arrays, placement)


@pytest.mark.parametrize("varlen", [False, True])
def test_qkvpacked_window(facade, monkeypatch, placement, varlen):
    monkeypatch.setattr(facade, "_native_function", lambda name: None)
    arrays = inputs(5, 5, heads=2, kv_heads=2)
    tensors = [torch.tensor(a, device=placement[0], dtype=placement[1]) for a in arrays]
    packed = torch.stack(tensors, dim=2)
    with torch.no_grad():
        if varlen:
            cu = torch.tensor([0, 2, 5], device=placement[0], dtype=torch.int32)
            result = facade.flash_attn_varlen_qkvpacked_func(
                packed[0], cu, 3, causal=True, window_size=(1, 0), softmax_scale=.375)
            expected = np.concatenate([reference(*(a[:, lo:hi] for a in arrays), True, (1, 0), .375)[0]
                                       for lo, hi in ((0, 2), (2, 5))], axis=0)
        else:
            result = facade.flash_attn_qkvpacked_func(
                packed, causal=True, window_size=(1, 0), softmax_scale=.375)
            expected = reference(*arrays, True, (1, 0), .375)
    check(result, expected, tensors, arrays, placement)


@pytest.mark.parametrize("name", ["flash_attn_func", "flash_attn_qkvpacked_func",
    "flash_attn_kvpacked_func", "flash_attn_varlen_func",
    "flash_attn_varlen_qkvpacked_func", "flash_attn_varlen_kvpacked_func"])
def test_native_entry_receives_window_and_remaining_arguments(facade, monkeypatch, name):
    # This is a forwarding contract only, not native kernel validation.
    function = getattr(facade, name)
    signature = inspect.signature(function)
    assert "window_size" in signature.parameters
    names = list(signature.parameters)
    causal_slot = names.index("causal")
    prefix = [object() for _ in range(causal_slot)]
    tail = object()
    result = object()
    seen = []
    monkeypatch.setattr(facade, "_native_function", lambda requested: (
        lambda *args, **kwargs: (seen.append((requested, args, kwargs)), result)[1]))
    assert function(*prefix, True, (2, 1), tail, deterministic=True) is result
    assert seen == [(name, tuple(prefix) + (True, (2, 1), tail), {"deterministic": True})]


def test_fa_causal_alignment_does_not_change_standard_sdpa(facade, monkeypatch, placement):
    monkeypatch.setattr(facade, "_native_function", lambda name: None)
    arrays = [np.zeros((1, 1, 1, 1), np.float32),
              np.zeros((1, 3, 1, 1), np.float32),
              np.array([1., 2., 3.], np.float32).reshape(1, 3, 1, 1)]
    tensors = [torch.tensor(a, device=placement[0], dtype=placement[1]) for a in arrays]
    q, k, v = tensors
    with torch.no_grad():
        fa = facade.flash_attn_func(q, k, v, causal=True)
        standard = torch.nn.functional.scaled_dot_product_attention(
            q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3),
            v.permute(0, 2, 1, 3), is_causal=True, dropout_p=0.).permute(0, 2, 1, 3)
    # Zero scores average legal keys: FA sees all three, SDPA sees only key 0.
    check(fa, np.full((1, 1, 1, 1), 2.), tensors, arrays, placement)
    check(standard, np.ones((1, 1, 1, 1)), tensors, arrays, placement)


def test_varlen_empty_query_and_key_segments_are_isolated(facade, monkeypatch, placement):
    monkeypatch.setattr(facade, "_native_function", lambda name: None)
    # Segment 0 has no queries and poison values; segment 1 has no keys and
    # must emit zero; segment 2 must see only its own value 3.
    arrays = [np.zeros((2, 1, 1), np.float32),
              np.zeros((3, 1, 1), np.float32),
              np.array([8., 16., 3.], np.float32).reshape(3, 1, 1)]
    cu_arrays = [np.array([0, 0, 1, 2], np.int32),
                 np.array([0, 2, 2, 3], np.int32)]
    tensors = [torch.tensor(a, device=placement[0], dtype=placement[1]) for a in arrays]
    cu = [torch.tensor(a, device=placement[0], dtype=torch.int32) for a in cu_arrays]
    with torch.no_grad():
        result = facade.flash_attn_varlen_func(
            *tensors, *cu, 1, 2, causal=True, window_size=(-1, -1))
    check(result, np.array([0., 3.]).reshape(2, 1, 1),
          tensors + cu, arrays + cu_arrays, placement)
