"""BF16 reduction settings reach real CUDA calls and survive deferred execution."""
from _helpers import capability as _test_capability
from _helpers.precision_reference import round_bfloat16 as _bf16

import numpy as np
import pytest
import jittor as jt
import torch

pytestmark = pytest.mark.cuda


def _data():
    rng = np.random.RandomState(1729)
    return (_bf16(rng.normal(0, .7, (128, 768))),
            _bf16(rng.normal(0, .04, (768, 8))))


@pytest.fixture(autouse=True)
def _preserve_precision():
    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime required')
    policy = torch.backends.cuda.matmul
    previous = (policy.allow_bf16_reduced_precision_reduction,
                policy.allow_bf16_reduced_precision_reduction_split_k)
    precision = torch.get_float32_matmul_precision()
    fallback = jt.core.backend_fallback_count()
    try:
        torch.set_float32_matmul_precision('highest')
        yield
    finally:
        policy.allow_bf16_reduced_precision_reduction = previous
        torch.set_float32_matmul_precision(precision)
    assert jt.core.backend_fallback_count() == fallback


def _tensor(value, dtype=torch.bfloat16, requires_grad=False):
    result = torch.tensor(value, dtype=dtype, device='cuda:0', requires_grad=requires_grad)
    result.sync()
    assert str(result.device) == 'cuda:0'
    return result


def _host(value, dtype=torch.bfloat16):
    value.sync()
    assert str(value.device) == 'cuda:0' and value.dtype == dtype
    return value.detach().float().cpu().numpy()


def test_reduction_api_modes_and_validation():
    policy = torch.backends.cuda.matmul
    for setting, expected in [(True, (True, True)), (False, (False, True)),
                              ((False, False), (False, False)), ([False], (False, True))]:
        policy.allow_bf16_reduced_precision_reduction = setting
        assert (policy.allow_bf16_reduced_precision_reduction,
                policy.allow_bf16_reduced_precision_reduction_split_k) == expected
    for bad in [[], [False, True, True], [1], 'false', None]:
        with pytest.raises(TypeError):
            policy.allow_bf16_reduced_precision_reduction = bad
    with pytest.raises(RuntimeError):
        policy.allow_bf16_reduced_precision_reduction = (True, False)
    with pytest.raises(AttributeError):
        policy.allow_bf16_reduced_precision_reduction_split_k = False


@pytest.mark.parametrize('family', ['matmul', 'batched', 'accumulating'])
def test_full_reduction_is_captured_before_later_setting_change(family):
    a, b = _data()
    if family == 'batched':
        a = np.stack([a, a * .5]); b = np.stack([b, b * .5])
    x, weight = _tensor(a), _tensor(b)
    reference = _bf16(a.astype(np.float64) @ b.astype(np.float64))
    with jt.flag_scope(auto_flush_ops=0):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        if family == 'accumulating':
            result = jt.compile_extern.cublas_ops.cublas_acc_matmul(x, weight, 0, 0, -1, -1, 0, 0)
        else:
            result = torch.matmul(x, weight)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        actual = _host(result)
    np.testing.assert_allclose(actual, reference, rtol=.016, atol=1e-5)


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
def test_bf16_setting_does_not_change_other_compute_dtypes(dtype):
    a, b = _data(); x, weight = _tensor(a, dtype), _tensor(b, dtype)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    before = _host(torch.matmul(x, weight), dtype)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    restricted = _host(torch.matmul(x, weight), dtype)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    after = _host(torch.matmul(x, weight), dtype)
    np.testing.assert_array_equal(restricted, before)
    np.testing.assert_array_equal(after, before)


def test_lt_algorithm_cache_separates_reduction_modes():
    from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import lt_linear_cuda
    a, b = _data(); bias = _bf16(np.linspace(-.1, .1, b.shape[1]))
    x, weight, shift = _tensor(a), _tensor(b.T.copy()), _tensor(bias)
    reference = _bf16(a.astype(np.float64) @ b.astype(np.float64) + bias.astype(np.float64))
    outputs = {}
    for setting in [False, True, (False, False), False, (False, False)]:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = setting
        out = lt_linear_cuda(x, weight, shift)
        assert out is not None, 'the intended Lt route must execute'
        actual = _host(out)
        key = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
               torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
        if not key[0]:
            np.testing.assert_allclose(actual, reference, rtol=.016, atol=1e-5)
        if key in outputs:
            np.testing.assert_array_equal(actual, outputs[key])
        outputs[key] = actual.copy()


@pytest.mark.parametrize("shape", [(16, 32, 8), (32, 128, 128)])
def test_restricted_linear_preserves_first_order_gradients(shape):
    rows, cin, cout = shape
    rng = np.random.RandomState(1730)
    a = _bf16(rng.normal(0, .5, (rows, cin)))
    b = _bf16(rng.normal(0, .2, (cout, cin)))
    x, weight, bias = _tensor(a, requires_grad=True), _tensor(b, requires_grad=True), _tensor(np.zeros(cout), requires_grad=True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    loss = torch.nn.functional.linear(x, weight, bias).float().sum()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    before = jt.core._get_float32_precision()
    loss.backward()
    assert jt.core._get_float32_precision() == before
    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is True
    references = (_bf16(np.broadcast_to(b.astype(np.float64).sum(0), a.shape)),
                  _bf16(np.broadcast_to(a.astype(np.float64).sum(0), b.shape)),
                  np.full(cout, rows, dtype=np.float32))
    for value, expected in zip((x.grad, weight.grad, bias.grad), references):
        np.testing.assert_allclose(_host(value), expected, rtol=.016, atol=1e-4)


def test_cpu_placement_survives_bf16_precision_setting():
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    a = np.arange(12, dtype=np.float32).reshape(3, 4) / 8
    b = np.arange(8, dtype=np.float32).reshape(4, 2) / 4
    result = torch.matmul(torch.tensor(a, device='cpu'), torch.tensor(b, device='cpu'))
    assert str(result.device) == 'cpu'
    np.testing.assert_allclose(result.numpy(), a @ b, rtol=1e-6, atol=1e-6)


def test_raw_precision_snapshot_is_read_only_and_preserves_unset_fields():
    frontend = jt.core._set_tensor_frontend_type(jt.Var)
    previous = jt.core._get_float32_precision()
    try:
        for raw in [(-1, -1, -1), (0, 2, 1), (2, 1, 0)]:
            jt.core._reset_float32_precision(raw)
            assert jt.core._get_float32_precision() == raw
            assert jt.core._get_float32_precision() == raw
    finally:
        try:
            jt.core._reset_float32_precision(previous)
        finally:
            jt.core._reset_tensor_frontend_type(frontend)


def test_biased_lt_default_policy_keeps_offset_views_and_cache_stable():
    from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import lt_linear_cuda
    a, b = _data()
    bias = _bf16(np.linspace(-.1, .1, b.shape[1]))
    x, weight, shift = _tensor(a), _tensor(b.T.copy()), _tensor(bias)
    backing = _tensor(np.concatenate((np.zeros(1, np.float32), a.ravel())))
    offset = backing[1:].reshape(a.shape)
    offset.sync()
    assert offset._storage_is_contiguous() and offset._storage_offset() == 1
    assert offset.data_ptr() == backing.data_ptr() + 2
    aligned_pointer, offset_pointer = x.data_ptr(), offset.data_ptr()
    aligned_bytes = min(256, aligned_pointer & -aligned_pointer)
    offset_bytes = min(256, offset_pointer & -offset_pointer)
    assert aligned_bytes != offset_bytes, 'A/B must exercise different capped alignments'
    reference = _bf16(a.astype(np.float64) @ b.astype(np.float64) + bias.astype(np.float64))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    outputs = []
    for value in (x, offset, x):
        result = lt_linear_cuda(value, weight, shift)
        assert result is not None, 'the intended biased Lt route must execute'
        actual = _host(result)
        np.testing.assert_allclose(actual, reference, rtol=.02, atol=.02)
        outputs.append(actual.copy())
    np.testing.assert_array_equal(outputs[0], outputs[2])
    np.testing.assert_array_equal(_host(offset), a)
    assert offset._storage_offset() == 1
    assert offset.data_ptr() == backing.data_ptr() + 2
