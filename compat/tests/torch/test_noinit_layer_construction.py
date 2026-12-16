"""Torch-owned constructors respect public initialization and meta registration."""
import numpy as np
import pytest
import torch

from _rng_init_support import preserve_random_streams


@pytest.fixture(autouse=True)
def preserve_streams():
    with preserve_random_streams():
        yield


def state():
    return torch.get_rng_state().numpy().copy()


def values(tensor):
    return tensor.detach().cpu().float().numpy().copy()


@pytest.mark.parametrize("layer", ["linear", "embedding"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hf_no_init_does_not_consume_cpu_stream(layer, dtype):
    transformers = pytest.importorskip("transformers.modeling_utils")
    torch.manual_seed(42)
    before = state()
    original = torch.nn.init.normal_
    with transformers.no_init_weights():
        if layer == "linear":
            module = torch.nn.Linear(7, 5, dtype=dtype, device="cpu")
        else:
            module = torch.nn.Embedding(7, 5, dtype=dtype, device="cpu")
        assert torch.nn.init.normal_ is not original
        assert module.weight.dtype == dtype and module.weight.device.type == "cpu"
    assert torch.nn.init.normal_ is original
    np.testing.assert_array_equal(state(), before)


@pytest.mark.parametrize("layer", ["linear", "embedding"])
def test_accelerate_registers_meta_before_dynamic_reset_without_real_rng(layer):
    accelerate = pytest.importorskip("accelerate")
    base = torch.nn.Linear if layer == "linear" else torch.nn.Embedding
    events = []

    class Observed(base):
        def reset_parameters(self):
            events.append((self.weight.is_meta, self.weight.device.type))
            super().reset_parameters()

    torch.manual_seed(42)
    before = state()
    with accelerate.init_empty_weights():
        module = Observed(7, 5)
    assert events == [(True, "meta")]
    assert module.weight.is_meta
    np.testing.assert_array_equal(state(), before)


@pytest.mark.parametrize("layer", ["linear", "embedding"])
def test_subclass_reset_runs_once_and_uses_public_initializer(layer, monkeypatch):
    base = torch.nn.Linear if layer == "linear" else torch.nn.Embedding
    events = []

    class Custom(base):
        def reset_parameters(self):
            events.append(tuple(self.weight.shape))
            torch.nn.init.constant_(self.weight, 0.25)
            if layer == "linear" and self.bias is not None:
                torch.nn.init.zeros_(self.bias)

    module = Custom(7, 5)
    assert events == [tuple(module.weight.shape)]
    np.testing.assert_array_equal(values(module.weight), np.full(module.weight.shape, 0.25))
    initializer = "kaiming_uniform_" if layer == "linear" else "normal_"
    calls = []

    def _skip_init(tensor, *args, **kwargs):
        calls.append(tuple(tensor.shape))

    monkeypatch.setattr(torch.nn.init, initializer, _skip_init)
    base(7, 5)
    assert calls == [(5, 7) if layer == "linear" else (7, 5)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_linear_constructor_matches_public_reset_recipe(dtype):
    torch.manual_seed(42)
    module = torch.nn.Linear(7, 5, dtype=dtype, device="cpu")
    actual = values(module.weight), values(module.bias), state()
    torch.manual_seed(42)
    weight = torch.empty(5, 7, dtype=dtype, device="cpu")
    bias = torch.empty(5, dtype=dtype, device="cpu")
    torch.nn.init.kaiming_uniform_(weight, a=5 ** 0.5)
    torch.nn.init.uniform_(bias, -7 ** -0.5, 7 ** -0.5)
    for left, right in zip(actual, (values(weight), values(bias), state())):
        np.testing.assert_array_equal(left, right)
    assert list(module.state_dict()) == ["weight", "bias"]
    assert module.weight.is_leaf and module.weight.requires_grad
    assert torch.nn.Linear(7, 5, bias=False).bias is None


def test_embedding_supplied_weight_freeze_padding_and_shape():
    supplied = torch.arange(35, dtype=torch.float32).reshape(7, 5)
    torch.manual_seed(42)
    before = state()
    module = torch.nn.Embedding(7, 5, padding_idx=-1, _weight=supplied, _freeze=True)
    np.testing.assert_array_equal(state(), before)
    np.testing.assert_array_equal(values(module.weight), values(supplied))
    assert module.padding_idx == 6 and not module.weight.requires_grad
    assert list(module.state_dict()) == ["weight"]
    with pytest.raises(AssertionError):
        torch.nn.Embedding(7, 5, _weight=torch.empty(5, 7))
    for index in (-8, 7):
        with pytest.raises(AssertionError):
            torch.nn.Embedding(7, 5, padding_idx=index)
    fresh = torch.nn.Embedding(7, 5, padding_idx=-1)
    np.testing.assert_array_equal(values(fresh.weight)[6], np.zeros(5))
    assert fresh.weight.requires_grad


def test_native_initializers_are_not_replaced_by_frontend_patch(monkeypatch):
    import jittor as jt
    import jittor.init as native_init
    native_uniform = native_init.uniform
    native_gauss = native_init.gauss
    calls = []

    def _skip_init(*args, **kwargs):
        calls.append(True)

    monkeypatch.setattr(torch.nn.init, "uniform_", _skip_init)
    monkeypatch.setattr(torch.nn.init, "normal_", _skip_init)
    linear = jt.nn.Linear(7, 5)
    embedding = jt.nn.Embedding(7, 5)
    assert native_init.uniform is native_uniform and native_init.gauss is native_gauss
    assert tuple(linear.weight.shape) == (5, 7)
    assert tuple(embedding.weight.shape) == (7, 5)
    assert not calls


@pytest.mark.parametrize("device", ["meta", torch.device("meta")])
def test_tensor_to_meta_has_real_storage_identity_and_no_copy_out(device):
    source = torch.tensor(1.25, dtype=torch.float32, requires_grad=True)
    before = state()
    meta = source.to(device, dtype=torch.float64)
    assert meta.is_meta and meta.device.type == "meta"
    assert tuple(meta.shape) == () and meta.dtype == torch.float64
    assert meta.requires_grad and meta.data_ptr() == 0
    source_parameter = torch.nn.Parameter(source)
    converted_parameter = source_parameter.to(device)
    assert type(converted_parameter) is torch.Tensor and converted_parameter.is_meta
    parameter = torch.nn.Parameter(meta, requires_grad=False)
    assert parameter.is_meta and parameter.data_ptr() == 0 and not parameter.requires_grad
    assert tuple(parameter.shape) == () and parameter.dtype == torch.float64
    assert meta.to(device) is meta
    assert meta.to(device, copy=True) is not meta
    integer = meta.to(dtype=torch.int64)
    assert integer.is_meta and integer.dtype == torch.int64 and not integer.requires_grad
    other = torch.empty(3, device="meta", dtype=torch.float64)
    inherited = source.to(other)
    assert inherited.is_meta and inherited.dtype == torch.float64 and tuple(inherited.shape) == ()
    with pytest.raises(NotImplementedError, match="Cannot copy out of meta"):
        meta.to("cpu")
    np.testing.assert_array_equal(state(), before)


@pytest.mark.parametrize("layer", ["linear", "embedding"])
def test_explicit_meta_constructor_has_no_real_rng_draw(layer):
    torch.manual_seed(42)
    before = state()
    base = torch.nn.Linear if layer == "linear" else torch.nn.Embedding
    module = base(7, 5, device="meta")
    assert module.weight.is_meta and module.weight.data_ptr() == 0
    np.testing.assert_array_equal(state(), before)
