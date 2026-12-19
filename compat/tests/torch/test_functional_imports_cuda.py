def test_functional_imports_cuda():
    import torch
    import torch.nn.functional as F

    assert torch.cuda.is_available()
    import jittor as jt
    native_exports = tuple(jt.nn.functional.__all__)
    namespace = {}
    exec("from typing import Optional\n"
         "from torch.nn.functional import *\n"
         "def scale(x, other_type: Optional[DType]): return x / math.sqrt(4)", namespace)
    assert namespace["DType"] is F.DType is int
    assert namespace["math"] is F.math
    assert not {"DType", "math"}.intersection(native_exports)
    x = torch.ones(1, device="cuda")
    y = namespace["scale"](x, None)
    assert y.device == x.device and y.item() == 0.5


def test_optional_mask_dtype_cuda():
    import pytest
    import torch
    import torch.nn.functional as F

    assert F._none_or_dtype(None) is None
    for dtype in (torch.bool, torch.float32, torch.bfloat16):
        mask = torch.ones((2, 3), device="cuda", dtype=dtype)
        assert mask.is_cuda and F._none_or_dtype(mask) == mask.dtype
    with pytest.raises(RuntimeError):
        F._none_or_dtype(0)
