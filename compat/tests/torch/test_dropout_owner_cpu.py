"""CPU fallback and namespace isolation for the Torch CUDA dropout selector."""
import inspect
import numpy as np
import pytest
import torch
import jittor as jt
from jittor.nn.modules.dropout import Dropout as NativeDropout
from jittor.nn.functional.dropout import dropout as native_dropout
from _rng_init_support import preserve_random_streams


@pytest.fixture(autouse=True)
def preserve_streams():
    with preserve_random_streams():
        yield


def test_target_module_owner_does_not_replace_native_execute():
    assert torch.nn.Dropout is not NativeDropout
    assert NativeDropout.execute.__module__ == "jittor.nn.modules.dropout"
    assert "jt.nn.dropout" in inspect.getsource(NativeDropout.execute)
    assert torch.nn.Dropout.execute.__module__ == "jittor.compat.torch.installers.nn.dropout"


@pytest.mark.parametrize("training,p", [(False,.05),(True,0.0)])
def test_identity_shortcuts_do_not_consume_cpu_rng(training,p):
    x = torch.tensor([1.,-2.,3.],device="cpu")
    before = torch.get_rng_state().numpy().copy()
    y = torch.nn.functional.dropout(x,p=p,training=training)
    assert y is x
    np.testing.assert_array_equal(torch.get_rng_state().numpy(),before)


@pytest.mark.parametrize("count", [0,7,32])
def test_cpu_fallback_reuses_native_values_and_stream(count):
    x = torch.ones(count,dtype=torch.float32,device="cpu")
    state = torch.get_rng_state()
    actual = torch.nn.functional.dropout(x,p=.25,training=True).numpy().copy()
    final = torch.get_rng_state().numpy().copy()
    torch.set_rng_state(state)
    expected = native_dropout(x,p=.25,training=True).numpy().copy() if count else x.numpy().copy()
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(torch.get_rng_state().numpy(),final)


def test_module_and_functional_same_owner_after_restore():
    x = torch.ones(32,device="cpu")
    layer = torch.nn.Dropout(.25)
    layer.train()
    state = torch.get_rng_state()
    a = layer(x).numpy().copy()
    torch.set_rng_state(state)
    b = torch.nn.functional.dropout(x,p=.25,training=True).numpy().copy()
    np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize("bad", [-.1,1.1,float("nan")])
def test_invalid_probability_is_explicit(bad):
    with pytest.raises(ValueError):
        torch.nn.functional.dropout(torch.ones(2),p=bad)


def test_inplace_does_not_silently_return_out_of_place_result():
    x = torch.ones(2)
    with pytest.raises(NotImplementedError,match="inplace"):
        torch.nn.functional.dropout(x,inplace=True)
    with pytest.raises(NotImplementedError,match="inplace"):
        torch.nn.Dropout(inplace=True)(x)
