import pytest
import torch


def test_disable_dynamo_call():
    seen = []

    @torch._disable_dynamo
    def forward(value):
        seen.append(value)
        return value + 1

    assert forward(1) == 2
    assert seen == [1]
    with pytest.raises(TypeError):
        forward(None)
    assert seen == [1, None]
