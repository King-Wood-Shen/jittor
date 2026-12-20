"""CUDA BF16 LayerNorm preserves repeatability and differentiable FP32 statistics."""
import numpy as np
import pytest
from _helpers import capability as _test_capability
from _helpers.precision_reference import round_bfloat16 as _bf16

pytestmark = pytest.mark.cuda


def _data():
    rng = np.random.RandomState(917)
    x = _bf16(rng.normal(0.0, 0.7, (2, 3, 768)))
    weight = _bf16(np.linspace(0.5, 1.5, 768))
    bias = _bf16(np.linspace(-0.125, 0.125, 768))
    return x, weight, bias


def _reference(x, weight, bias, eps):
    x, weight, bias = (v.astype(np.float64) for v in (x, weight, bias))
    centered = x - x.mean(-1, keepdims=True)
    inv = 1.0 / np.sqrt((centered * centered).mean(-1, keepdims=True) + eps)
    normalized = centered * inv
    return normalized, inv, _bf16(normalized * weight + bias)


def _cuda(jt):
    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('CUDA runtime required')


def _tensor(jt, value, requires_grad):
    result = jt.array(value).bfloat16()
    result.start_grad() if requires_grad else result.stop_grad()
    result.sync()
    assert result.location() == 'device' and result.device_id >= 0
    return result


@pytest.mark.parametrize('input_grad,affine_grad', [(False, False), (False, True),
                                                    (True, False), (True, True)])
def test_cuda_bfloat16_layer_norm_repeated_forward(input_grad, affine_grad):
    import jittor as jt
    _cuda(jt)
    values = _data()
    _, _, expected = _reference(*values, 1e-5)
    first = None
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        for _ in range(6):
            x, weight, bias = [_tensor(jt, v, g) for v, g in
                               zip(values, (input_grad, affine_grad, affine_grad))]
            output = jt.nn.layer_norm(x, (768,), weight, bias, 1e-5)
            output.sync()
            assert output.location() == 'device' and output.device_id >= 0
            assert str(output.dtype).replace('torch.', '') == 'bfloat16'
            actual = output.float32().numpy()
            np.testing.assert_allclose(actual, expected, rtol=1.6e-2, atol=1e-5)
            if first is not None:
                np.testing.assert_array_equal(actual, first)
            first = actual.copy()
    assert jt.core.backend_fallback_count() == initial


def test_cuda_bfloat16_layer_norm_gradient_and_mixed_hvp():
    import jittor as jt
    _cuda(jt)
    values = _data()
    normalized, inv, output_ref = _reference(*values, 1e-5)
    coeff = np.linspace(0.25, 1.25, normalized.size).reshape(normalized.shape).astype(np.float32)
    seed = _bf16(np.linspace(-0.75, 0.5, normalized.size).reshape(normalized.shape))
    weight_ref = values[1].astype(np.float64)
    # The final BF16 output cast also rounds its incoming cotangent.
    dy = _bf16(coeff * output_ref).astype(np.float64)
    weighted = dy * weight_ref
    dx_ref = inv * (weighted - weighted.mean(-1, keepdims=True)
                   - normalized * (weighted * normalized).mean(-1, keepdims=True))
    dw_ref = (dy * normalized).sum((0, 1))
    db_ref = dy.sum((0, 1))
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        x, weight, bias = [_tensor(jt, v, True) for v in values]
        output = jt.nn.layer_norm(x, (768,), weight, bias, 1e-5)
        loss = (output.float32().sqr() * jt.array(coeff) * 0.5).sum()
        gradients = jt.grad(loss, [x, weight, bias], retain_graph=True)
        mixed = jt.grad((gradients[0].float32() * jt.array(seed)).sum(), weight)
        # Native add backward retains its FP32 cotangent for the bias;
        # multiply and the custom input backward narrow their own gradients.
        expected_values = (('dx', dx_ref, 'bfloat16'),
                           ('dw', dw_ref, 'bfloat16'),
                           ('db', db_ref, 'float32'))
        for value, (name, expected, dtype) in zip(gradients, expected_values):
            value.sync()
            assert value.location() == 'device' and value.device_id >= 0, name
            assert str(value.dtype).replace('torch.', '') == dtype, name
            expected = _bf16(expected) if dtype == 'bfloat16' else expected.astype(np.float32)
            np.testing.assert_allclose(value.float32().numpy(), expected,
                                       rtol=1.6e-2, atol=1e-4, err_msg=name)
        # The original native graph rounds BF16 partial cotangents. Its
        # nonlinear HVP is not the continuously differentiated FP64 formula.
        # Compare the unchanged native autodiff contract across only the
        # statistics-reduction change; an independent linear-loss HVP below
        # checks a closed form with those partial-gradient roundings.
        from jittor.nn.functional import normalization as norm
        old_x, old_weight, old_bias = [_tensor(jt, v, True) for v in values]
        old_normalized = norm._ln_normalize(old_x, [-1], 1e-5)
        old_output = norm._restore_half_dtype(old_normalized * old_weight + old_bias, old_x)
        old_loss = (old_output.float32().sqr() * jt.array(coeff) * 0.5).sum()
        old_dx = jt.grad(old_loss, old_x, retain_graph=True)
        old_mixed = jt.grad((old_dx.float32() * jt.array(seed)).sum(), old_weight)
        for value in (mixed, old_mixed):
            value.sync()
            assert value.location() == 'device' and value.device_id >= 0
            assert str(value.dtype).replace('torch.', '') == 'bfloat16'
        np.testing.assert_allclose(mixed.float32().numpy(), old_mixed.float32().numpy(),
                                   rtol=1.6e-2, atol=1e-4)
        assert np.any(mixed.float32().numpy() != 0)
    assert jt.core.backend_fallback_count() == initial


def test_cuda_bfloat16_layer_norm_linear_loss_mixed_hvp():
    import jittor as jt
    _cuda(jt)
    values = _data()
    normalized, inv, _ = _reference(*values, 1e-5)
    coeff = np.linspace(0.25, 1.25, normalized.size).reshape(normalized.shape).astype(np.float32)
    seed = _bf16(np.random.RandomState(918).normal(size=normalized.shape))
    seed64 = seed.astype(np.float64)
    projected = (seed64 - seed64.mean(-1, keepdims=True)
                 - normalized * (seed64 * normalized).mean(-1, keepdims=True))
    # Native multiply backward narrows each weight-gradient partial before
    # broadcast backward sums it. The final BF16 output cast rounds dy too.
    partial = _bf16(inv * projected * _bf16(coeff).astype(np.float64))
    expected = _bf16(partial.astype(np.float64).sum((0, 1)))
    initial = jt.core.backend_fallback_count()
    first = None
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        for _ in range(3):
            x, weight, bias = [_tensor(jt, v, True) for v in values]
            output = jt.nn.layer_norm(x, (768,), weight, bias, 1e-5)
            dx = jt.grad((output.float32() * jt.array(coeff)).sum(), x, retain_graph=True)
            mixed = jt.grad((dx.float32() * jt.array(seed)).sum(), weight)
            mixed.sync()
            assert mixed.location() == 'device' and mixed.device_id >= 0
            assert str(mixed.dtype).replace('torch.', '') == 'bfloat16'
            actual = mixed.float32().numpy()
            np.testing.assert_allclose(actual, expected, rtol=1.6e-2, atol=1e-4)
            if first is not None:
                np.testing.assert_array_equal(actual, first)
            first = actual.copy()
        assert np.any(first != 0)
    assert jt.core.backend_fallback_count() == initial


@pytest.mark.parametrize("width,fp32_affine", [(1152, True), (1152, False), (3584, False), (4608, False)])
def test_cuda_bfloat16_layer_norm_affine_inference(width, fp32_affine):
    import jittor as jt
    _cuda(jt)
    rng = np.random.RandomState(width)
    values = _bf16(rng.normal(size=(1, 97, width)))
    scale = np.linspace(0.55, 1.15, width, dtype=np.float32)
    offset = np.linspace(-0.07, 0.11, width, dtype=np.float32)
    if not fp32_affine:
        scale, offset = _bf16(scale), _bf16(offset)
    _, _, expected = _reference(values, scale, offset, 1e-6)
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        first = None
        for _ in range(4):
            x = _tensor(jt, values, False)
            w, b = (jt.array(a).stop_grad() for a in (scale, offset))
            if not fp32_affine:
                w, b = w.bfloat16(), b.bfloat16()
            y = jt.nn.layer_norm(x, (width,), w, b, 1e-6)
            y.sync()
            assert y.location() == 'device' and y.device_id == x.device_id
            assert str(y.dtype).replace('torch.', '') == 'bfloat16'
            actual = y.float32().numpy()
            np.testing.assert_allclose(actual, expected, rtol=1.6e-2, atol=1e-5)
            if first is not None:
                np.testing.assert_array_equal(actual, first)
            first = actual.copy()
    assert jt.core.backend_fallback_count() == initial
