"""Module-level operator definitions must use the existing device dispatcher."""
import pytest
import torch


def test_define_uses_real_kernel():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = "test_device_define::increment"
    schema = "(Tensor x) -> Tensor"
    lib = torch.library.Library("test_device_define", "FRAGMENT")
    assert torch.library.define(name, schema, lib=lib) is None
    with pytest.raises(RuntimeError):
        torch.library.define(name, schema, lib=lib)

    @torch.library.register_fake(name, lib=lib)
    def meta(x):
        raise AssertionError("fake kernel called with real data")

    @torch.library.register_kernel(name, device, lib=lib)
    def increment(x):
        return x + 1

    @torch.library.register_kernel(name, None, lib=lib)
    def composite(x):
        return x - 1

    x = torch.tensor([2., 4.], device=device)
    result = torch.ops.test_device_define.increment(x)
    assert result.device == x.device
    assert result.tolist() == [3., 5.]


def test_unnamed_schema_and_overload():
    name = "test_device_define::transform.out"
    with pytest.raises(ValueError):
        torch.library.define(name, "transform(Tensor x) -> Tensor")
    torch.library.define(name, "(Tensor x) -> Tensor")

    @torch.library.register_kernel(name, "default")
    def transform(x):
        return x * 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor([2.], device=device)
    assert torch.ops.test_device_define.transform.out(x).tolist() == [4.]
