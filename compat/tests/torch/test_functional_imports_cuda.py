def test_functional_imports_cuda():
    import torch
    import torch.nn.functional as F

    assert torch.cuda.is_available()
    namespace = {}
    exec("from typing import Optional\n"
         "from torch.nn.functional import *\n"
         "def scale(x, other_type: Optional[DType]): return x / math.sqrt(4)", namespace)
    assert namespace["DType"] is F.DType is int
    x = torch.ones(1, device="cuda")
    y = namespace["scale"](x, None)
    assert y.device == x.device and y.item() == 0.5
