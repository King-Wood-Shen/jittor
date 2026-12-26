def test_tensor_base_binding():
    import torch
    assert issubclass(torch.Tensor, torch._C.TensorBase)
    assert torch._C.TensorBase.data_ptr is torch.Tensor.data_ptr
