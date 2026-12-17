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
    assert torch.ops.test_device_define.transform.overloads() == ["out"]
    assert torch.ops.test_device_define.transform.out(x).tolist() == [4.]


def test_api_version_order_and_xpu_capability():
    from packaging.version import Version

    previous = torch.__version__
    toggle = getattr(torch, "compat_report_torch_api_version", None)
    try:
        if toggle:
            toggle(True)
        v = torch.__version__
        assert isinstance(v, str)
        expected = Version(str(v))
        assert (v >= (2, 6)) == (expected >= Version("2.6"))
        assert (v < "2.9") == (expected < Version("2.9"))
        assert (v > [2, 8]) == (expected > Version("2.8"))
        assert (v <= (2, 12)) == (expected <= Version("2.12"))
        assert isinstance(torch._C._has_xpu, bool)
        if toggle:
            assert not torch._C._has_xpu and not torch.xpu.is_available()
    finally:
        if toggle:
            toggle(previous == torch.__torch_version__)
    assert previous == torch.__version__
