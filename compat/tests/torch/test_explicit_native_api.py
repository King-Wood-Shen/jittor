"""Independent namespace publication and native mathematical delegation."""
import importlib
import os
import pickle

import numpy as np
import pytest
import jittor as jt

from jittor.compat.torch.context import get_install_context
from jittor.compat.torch.tensor_state import compatibility_owner


@pytest.fixture
def frontend():
    target = compatibility_owner(jt)
    if target is jt:
        pytest.skip("independent frontend contract")
    return target


def test_completed_namespace_does_not_inherit_backend_attributes(frontend, monkeypatch):
    assert frontend._sealed
    for name in ("flags", "core", "runtime", "config", "clean_graph", "op_compiler"):
        assert not hasattr(frontend, name)
        assert name not in dir(frontend)
    marker = object()
    monkeypatch.setattr(jt, "native_only_new_attribute", marker, raising=False)
    assert not hasattr(frontend, "native_only_new_attribute")
    monkeypatch.setattr(frontend, "native_only_new_attribute", "local", raising=False)
    assert jt.native_only_new_attribute is marker


def test_native_operations_have_stable_objects_and_frontend_results(frontend):
    owner = importlib.import_module("jittor.compat.torch.native_api")
    from jittor.compat.torch.fidelity import fidelity_of
    for name in ("sin", "cos", "exp", "matmul"):
        function = getattr(frontend, name)
        assert function is getattr(owner, name)
        assert pickle.loads(pickle.dumps(function)) is function
        assert fidelity_of("torch." + name).implementation is function
    value = frontend.tensor([0., 1.], requires_grad=True)
    result = frontend.sin(value)
    assert type(result) is frontend.Tensor
    result.sum().backward()
    np.testing.assert_allclose(value.grad.numpy(), np.cos([0., 1.]), rtol=1e-6)
    assert type(jt.array([1.])) is jt.Var


def test_native_module_facades_do_not_publish_imported_modules(frontend, monkeypatch):
    assert frontend.fft is not jt.fft
    assert frontend.linalg is not jt.linalg
    assert not hasattr(frontend.fft, "jt")
    for name in ("decompositions", "solving", "norms"):
        assert not hasattr(frontend.linalg, name)
    marker = object()
    monkeypatch.setattr(frontend.fft, "local_setting", marker, raising=False)
    assert not hasattr(jt.fft, "local_setting")
    assert type(frontend.fft.fftfreq(4)) is frontend.Tensor
    assert frontend.jit.ScriptModule is frontend.nn.Module
    assert frontend.jit.ScriptModule is not jt.Module


def test_native_rebinding_preserves_delegates_and_explicit_overrides(frontend, monkeypatch):
    from jittor.compat.torch.native_api import install
    context = get_install_context(jt)
    before = dict(context.state["native_torch_operations"])
    original = frontend.sin
    sentinel = lambda value: value
    monkeypatch.setattr(frontend.linalg, "svd", sentinel)
    install(context)
    assert frontend.sin is original
    assert frontend.linalg.svd is sentinel
    assert all(context.state["native_torch_operations"][name] is value
               for name, value in before.items())
    np.testing.assert_allclose(frontend.sin(frontend.tensor([0.])).numpy(), [0.])


def test_vmap_owner_is_stable_and_uses_context_local_scope(frontend):
    owner = importlib.import_module("jittor.compat.torch.installers.numerical.batching")
    assert frontend.vmap is owner.vmap
    value = frontend.tensor([[1., 2.], [3., 4.]])
    result = frontend.vmap(lambda item: item * 2)(value)
    np.testing.assert_array_equal(result.numpy(), [[2., 4.], [6., 8.]])


def test_vmap_preserves_real_singleton_dimensions_and_scalar_rank(frontend):
    values = np.arange(6, dtype=np.float32).reshape(3, 2, 1)
    tensor = frontend.tensor(values)
    result = frontend.vmap(lambda item: item)(tensor)
    assert tuple(result.shape) == values.shape
    np.testing.assert_array_equal(result.numpy(), values)
    scalars = frontend.vmap(lambda item: item.sum())(tensor)
    assert tuple(scalars.shape) == (3,)
    np.testing.assert_array_equal(scalars.numpy(), values.sum(axis=(1, 2)))


def test_manifest_describes_final_bindings_without_changing_native_functions(frontend):
    from jittor.compat.torch.api_manifest import API_PATHS, UNIMPLEMENTED_PATHS, resolve
    from jittor.compat.torch.fidelity import fidelity_of, register_fidelity, Fidelity
    for namespace, names in [*API_PATHS.items(), *UNIMPLEMENTED_PATHS.items()]:
        owner = resolve(frontend, namespace)
        assert owner is not None, namespace
        for name in names:
            assert hasattr(owner, name), namespace + "." + name
            implementation = getattr(owner, name, None)
            if isinstance(implementation, property):
                implementation = implementation.fget
            if callable(implementation):
                assert fidelity_of(namespace + "." + name).implementation is implementation
    source = jt.nn.functional.linear
    before = vars(source).copy()
    from jittor.compat.transaction import runtime_hook, release_runtime_hooks
    with runtime_hook("test-native-fidelity"):
        register_fidelity("torch.test_native_metadata", source, Fidelity.APPROXIMATE, "test")
        assert vars(source) == before
    release_runtime_hooks("test-native-fidelity")


@pytest.mark.parametrize("name,native", [
    ("bitwise_right_shift", "right_shift"),
    ("bitwise_left_shift", "left_shift"),
])
def test_shift_public_names_have_owned_native_delegates(frontend, name, native):
    from jittor.compat.torch import native_api
    from jittor.compat.torch.fidelity import fidelity_of
    api = getattr(frontend, name)
    assert frontend._sealed and name in vars(frontend) and name in frontend.__all__
    assert api is getattr(native_api, name)
    assert pickle.loads(pickle.dumps(api)) is api
    assert fidelity_of("torch." + name).implementation is api
    context = get_install_context(jt)
    assert context.state["native_torch_operations"][name] is getattr(jt, native)
    assert not hasattr(jt, name), "Torch spelling must not mutate the native owner"
    native_api.install(context)
    assert getattr(frontend, name) is api


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_shift_broadcasting_preserves_integer_frontend_device(frontend, dtype):
    device = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    values = np.array([[-1], [-2147483648], [0], [2147483647]], dtype=dtype)
    shifts = np.array([[0, 4, 28, 31]], dtype=dtype)
    x = frontend.tensor(values, device=device, dtype=getattr(frontend, dtype))
    y = frontend.tensor(shifts, device=device, dtype=getattr(frontend, dtype))
    result = frontend.bitwise_right_shift(x, y)
    assert type(result) is frontend.Tensor and str(result.device) == str(x.device)
    assert result.dtype == x.dtype and not result.requires_grad
    if device == "cuda":
        result.sync()
        assert result.location() == "device"
    np.testing.assert_array_equal(result.cpu().numpy(), np.right_shift(values, shifts))
    # Nonnegative, representable left-shift values avoid backend undefined overflow.
    left = frontend.tensor([[1], [3]], device=device, dtype=getattr(frontend, dtype))
    result = frontend.bitwise_left_shift(left, y[:, :3])
    assert type(result) is frontend.Tensor and result.dtype == left.dtype
    assert str(result.device) == str(left.device)
    if device == "cuda":
        result.sync()
        assert result.location() == "device"
    np.testing.assert_array_equal(result.cpu().numpy(), np.left_shift(np.array([[1], [3]], dtype=dtype), shifts[:, :3]))


@pytest.mark.parametrize("layout", ["zeros", "weight"])
def test_gptq_int4_unpack_shift_cast_add_mask(frontend, layout):
    device = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    # Negative packed words exercise sign propagation; low nibble 15 tests the
    # zero-point +1 wrap before masking. Exactly the public GPTQ4 unpack order.
    packed = np.array([[0x7654321f, -1], [-2147483648, 0x12345678]], dtype=np.int32)
    x = frontend.tensor(packed, device=device, dtype=frontend.int32)
    wf = frontend.tensor(np.arange(0, 32, 4, dtype=np.int32)[None], device=device, dtype=frontend.int32)
    if layout == "zeros":
        expanded = frontend.unsqueeze(x, 2).expand(-1, -1, 8)
        shifted = frontend.bitwise_right_shift(expanded, wf.unsqueeze(0))
        expected = np.right_shift(packed[:, :, None], np.arange(0, 32, 4, dtype=np.int32)[None, None, :]).astype(np.int8)
    else:
        expanded = frontend.unsqueeze(x, 1).expand(-1, 8, -1)
        shifted = frontend.bitwise_right_shift(expanded, wf.unsqueeze(-1))
        expected = np.right_shift(packed[:, None, :], np.arange(0, 32, 4, dtype=np.int32)[None, :, None]).astype(np.int8)
    unpacked = shifted.to(frontend.int8)
    if layout == "zeros":
        unpacked = unpacked + 1
        expected = (expected.astype(np.int16) + 1).astype(np.int8)
    result = frontend.bitwise_and(unpacked, 15)
    expected = np.bitwise_and(expected, np.int8(15))
    assert type(result) is frontend.Tensor and result.dtype == frontend.int8
    assert str(result.device) == str(x.device)
    if device == "cuda":
        result.sync()
        assert result.location() == "device"
    np.testing.assert_array_equal(result.cpu().numpy(), expected)
