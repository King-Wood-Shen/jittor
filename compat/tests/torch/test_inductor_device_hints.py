"""CUDA hardware hints can be queried without compiling an Inductor graph."""
import pickle

import pytest
import torch
from torch._inductor.runtime.hints import DeviceProperties


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_device_hints_match_selected_cuda_device():
    index = torch.cuda.current_device()
    prop = torch.cuda.get_device_properties(index)
    hints = DeviceProperties.create(torch.device("cuda", index))
    assert hints.index == index
    assert hints.multi_processor_count == prop.multi_processor_count
    assert hints.cc == 10 * prop.major + prop.minor
    assert pickle.loads(pickle.dumps(hints)) == hints
