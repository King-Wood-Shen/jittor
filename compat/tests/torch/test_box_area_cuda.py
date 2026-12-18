def test_box_area_cuda():
    import torch
    from torchvision.ops import box_area
    from torchvision.ops.boxes import box_area as boxes_area

    assert torch.cuda.is_available() and box_area is boxes_area
    for dtype, expected in [(torch.int64, torch.int64), (torch.int16, torch.int32),
                            (torch.float16, torch.float32), (torch.float32, torch.float32)]:
        boxes = torch.tensor([[0, 0, 756, 756], [1, 2, 4, 8]], device="cuda", dtype=dtype)
        areas = box_area(boxes)
        assert areas.dtype == expected and areas.device == boxes.device
        assert areas.tolist() == [571536, 18]
