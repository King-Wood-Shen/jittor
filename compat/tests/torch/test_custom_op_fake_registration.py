"""Registration must keep real implementations separate from shape inference."""
import pytest
import torch


def test_custom_op_fake_registration():
    name = "test_custom_op_handle::increment"

    @torch.library.custom_op(name, mutates_args=())
    def increment(x: int) -> int:
        return x + 1

    @increment.register_fake
    def fake(x):
        raise AssertionError("shape function reached on a real call")

    assert increment is torch.ops.test_custom_op_handle.increment
    assert increment._fake_impl is fake
    assert increment(4) == 5
    with pytest.raises(RuntimeError, match="already has a fake"):
        torch.library.register_fake(name, fake)
    assert increment._fake_impl is fake

    def replacement(x):
        return x

    assert increment.register_fake(replacement, allow_override=True) is replacement
    assert increment._fake_impl is replacement
    assert increment(5) == 6


def test_custom_op_explicit_function():
    def double(n: int) -> int:
        return 2 * n

    op = torch.library.custom_op("test_custom_op_handle::double", double, mutates_args=())

    @torch.library.register_fake(op)
    def fake(n):
        raise AssertionError("called metadata kernel")

    assert op._fake_impl is fake
    assert torch.ops.test_custom_op_handle.double(7) == 14
