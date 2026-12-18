import io

import torch


def test_load_meta_checkpoint():
    stream = io.BytesIO()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    value = torch.arange(8, device=device, dtype=torch.float32).reshape(2, 4)
    torch.save({"weight": value, "tag": 3}, stream)
    for location in ("meta", torch.device("meta"), device):
        stream.seek(0)
        state = torch.load(stream, map_location=location, weights_only=True)
        weight = state["weight"]
        assert state["tag"] == 3 and tuple(weight.shape) == (2, 4)
        assert weight.dtype == value.dtype
        assert weight.device.type == str(location)
        if location == device:
            assert weight.sum().item() == 28
