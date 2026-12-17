"""Python membership checks must not reduce or materialize Tensor contents."""
import pytest
import torch


@pytest.mark.parametrize("parameter", [False, True])
def test_tensor_membership_and_numeric_equality(parameter):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor([1., 2.], device=device)
    if parameter:
        x = torch.nn.Parameter(x)
    assert (x == None) is False  # noqa: E711
    assert (None != x) is True  # noqa: E711
    assert None not in [x, {}]
    assert None in [x, None]
    assert {x: 3}[x] == 3
    assert (x == 2.).tolist() == [False, True]
    assert (x == x).tolist() == [True, True]
    assert (x != 2.).tolist() == [True, False]
