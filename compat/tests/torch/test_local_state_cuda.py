def test_local_state_cuda():
    import pytest
    import torch

    assert torch.cuda.is_available()
    root = torch.nn.Module()
    root.v = torch.nn.Linear(2, 2, device="cuda")
    sd = {"v.weight": torch.ones((2, 2), device="cuda"),
          "v.other": torch.ones(1, device="cuda"),
          "t.other": torch.ones(1, device="cuda")}
    missing, extra, errors = [], [], []
    root._load_from_state_dict(sd, "", {}, True, missing, extra, errors)
    assert (missing, extra, errors) == ([], ["t.other"], [])
    root.v._load_from_state_dict(sd, "v.", {}, True, missing, extra, errors)
    assert (missing, extra, errors) == (["v.bias"], ["t.other", "v.other"], [])
    assert root.v.weight.sum().item() == 4
    with pytest.raises(RuntimeError):
        root.load_state_dict(sd, strict=True)
    sd["v.weight"] = torch.ones((2, 3), device="cuda")
    root.v._load_from_state_dict(sd, "v.", {}, False, [], [], errors)
    assert len(errors) == 1 and "size mismatch for v.weight" in errors[0]
