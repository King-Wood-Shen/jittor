"""Conv benchmark belongs to a Torch installation, not native global state."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import jittor as jt
from jittor.compat.torch.frontend import tensor_frontend


@pytest.fixture(autouse=True)
def preserve_policy():
    before = torch.backends.cudnn.benchmark
    token = jt.core._get_conv_benchmark_policy()
    try:
        yield
    finally:
        torch.backends.cudnn.benchmark = before
        jt.core._reset_conv_benchmark_policy(token)


def test_installation_default_is_false_without_a_native_write():
    from jittor.compat.torch.installers.cuda.api import CudaRuntimeState
    calls = []
    native = SimpleNamespace(set_benchmark=lambda value: calls.append(value),
                             get_benchmark=lambda: -1)
    with patch.dict(vars(jt), {"cudnn": native}):
        assert CudaRuntimeState().conv_benchmark is False
        for value in (False, True, False):
            torch.backends.cudnn.benchmark = value
            assert torch.backends.cudnn.benchmark is value
            assert torch.Tensor._frontend_conv_policy() == int(value)
        assert native.get_benchmark() == -1
    assert calls == []


@pytest.mark.parametrize("native_choice", [-1, 0, 1])
def test_explicit_torch_choices_do_not_change_native_choice(native_choice):
    native = SimpleNamespace(value=native_choice)
    native.get_benchmark = lambda: native.value
    native.set_benchmark = lambda value: setattr(native, "value", value)
    with patch.dict(vars(jt), {"cudnn": native}):
        for value in (True, False):
            torch.backends.cudnn.benchmark = value
            assert native.get_benchmark() == native_choice


def test_frontend_scope_reads_current_owner_and_restores_on_exception():
    initial = jt.core._get_conv_benchmark_policy()
    torch.backends.cudnn.benchmark = False
    with tensor_frontend(torch.Tensor, default_placement=False):
        assert jt.core._get_conv_benchmark_policy() == 0
        torch.backends.cudnn.benchmark = True
        with pytest.raises(ValueError, match="scope failure"):
            with tensor_frontend(torch.Tensor, default_placement=False):
                assert jt.core._get_conv_benchmark_policy() == 1
                raise ValueError("scope failure")
        assert jt.core._get_conv_benchmark_policy() == 0
    assert jt.core._get_conv_benchmark_policy() == initial
    assert torch.backends.cudnn.benchmark is True


def test_reentrant_checkpoint_rejects_conflicting_policy_write_before_state_change():
    def changing(value):
        torch.backends.cudnn.benchmark = True
        return value.square()

    with jt.flag_scope(use_cuda=0, auto_graph_replay=0):
        value = torch.tensor([1., -2.], device="cpu", requires_grad=True)
        torch.backends.cudnn.benchmark = False
        output = torch.utils.checkpoint.checkpoint(
            changing, value, use_reentrant=True, preserve_rng_state=False)
        # Restore the live owner so a replay setter's erroneous mutation is
        # visible, independently of the captured policy getter.
        torch.backends.cudnn.benchmark = False
        previous = jt.core._get_conv_benchmark_policy()
        with pytest.raises(RuntimeError, match="checkpoint replay cannot change"):
            output.sum().backward()
        assert torch.backends.cudnn.benchmark is False
        assert jt.core._get_conv_benchmark_policy() == previous


def test_checkpoint_replay_allows_assigning_the_captured_value():
    def unchanged(value):
        torch.backends.cudnn.benchmark = False
        return value.square()

    with jt.flag_scope(use_cuda=0, auto_graph_replay=0):
        value = torch.tensor([1., -2.], device="cpu", requires_grad=True)
        torch.backends.cudnn.benchmark = False
        output = torch.utils.checkpoint.checkpoint(
            unchanged, value, use_reentrant=True, preserve_rng_state=False)
        torch.backends.cudnn.benchmark = True
        output.sum().backward()
        np.testing.assert_array_equal(value.grad.numpy(), [2., -4.])


def test_native_policy_token_does_not_change_owner_default():
    torch.backends.cudnn.benchmark = False
    previous = jt.core._set_conv_benchmark_policy(1)
    try:
        assert jt.core._get_conv_benchmark_policy() == 1
        assert torch.backends.cudnn.benchmark is False
        with tensor_frontend(torch.Tensor, default_placement=False):
            assert jt.core._get_conv_benchmark_policy() == 0
        assert jt.core._get_conv_benchmark_policy() == 1
    finally:
        jt.core._reset_conv_benchmark_policy(previous)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_checkpoint_replay_keeps_policy_through_nested_module_scope(use_reentrant):
    seen = []

    class Inner(torch.nn.Module):
        def forward(self, value):
            seen.append(jt.core._get_conv_benchmark_policy())
            return value.square()

    module = torch.nn.Sequential(Inner())
    with jt.flag_scope(use_cuda=0, auto_graph_replay=0):
        value = torch.tensor([1., -2., 3.], device="cpu", requires_grad=True)
        torch.backends.cudnn.benchmark = False
        output = torch.utils.checkpoint.checkpoint(
            module, value, use_reentrant=use_reentrant, preserve_rng_state=False)
        torch.backends.cudnn.benchmark = True
        output.sum().backward()
        np.testing.assert_array_equal(value.grad.numpy(), [2., -4., 6.])
    assert len(seen) >= (2 if use_reentrant else 1) and set(seen) == {0}
    assert torch.backends.cudnn.benchmark is True
