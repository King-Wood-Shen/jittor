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
    from typing import List
    assert namespace["List"] is F.List is List
    assert namespace["math"] is F.math
    assert not {"DType", "math"}.intersection(native_exports)
    x = torch.ones(1, device="cuda")
    y = namespace["scale"](x, None)
    assert y.device == x.device and y.item() == 0.5
