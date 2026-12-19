import torch


def test_device_identity_and_string_comparison():
    for label in ("cpu", "cuda", "cuda:0", "meta"):
        device = torch.device(label)
        assert device == torch.device(label)
        assert hash(device) == hash(torch.device(label))
        assert device != label and label != device
        assert device != device.type
        assert len({device, label}) == 2
    assert torch.device("cuda") != torch.device("cuda:0")
