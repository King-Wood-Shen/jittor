"""Fused AdamW receives a scaler overflow without updating parameters."""
import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fused", [True, False, None])
def test_amp_adamw_overflow(fused):
    p = torch.nn.Parameter(torch.tensor([1., -2.], device="cuda"))
    opt = torch.optim.AdamW([p], lr=0.1, fused=fused)
    scaler = torch.amp.GradScaler("cuda")
    calls = []
    step = opt.step

    def observe(*args, **kwargs):
        calls.append(True)
        return step(*args, **kwargs)

    opt.step = observe
    for index, value in enumerate([1., float("inf"), 1.]):
        opt.zero_grad(set_to_none=True)
        x = torch.tensor([value, 2.], device="cuda")
        scaler.scale((p * x).sum()).backward()
        if index == 1:
            scaler.unscale_(opt)
            with pytest.raises(RuntimeError, match="[Cc]losure"):
                scaler.step(opt, closure=lambda: None)
        scaler.step(opt)
        scaler.update()
        assert "_amp_skip_adamw_update" not in vars(opt)
        state = opt.state_dict()["state"][0]
        assert int(state["step"].item()) == (1 if index < 2 else 2)
        current = [t.detach().cpu().numpy().copy() for t in
                   (p, state["exp_avg"], state["exp_avg_sq"])]
        if index == 0:
            before = current
        elif index == 1:
            for a, b in zip(before, current):
                np.testing.assert_array_equal(a, b)
            assert scaler.get_scale() == 32768.
        else:
            assert not np.array_equal(current[0], before[0])
    assert len(calls) == (3 if fused else 2)
