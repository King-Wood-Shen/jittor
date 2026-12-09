"""Single-worker preprocessing scopes must not disable CUDA training gradients."""
import threading

import jittor as jt
import pytest
import torch

from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.skipif(not jt.has_cuda, reason="requires a real CUDA device")
@pytest.mark.parametrize("scope_name", ("inference_mode", "no_grad"))
@pytest.mark.parametrize("prefetch_factor", (1, 2))
def test_single_worker_preprocessing_preserves_training_gradients(scope_name, prefetch_factor):
    entered = threading.Event()
    release = threading.Event()

    class Samples(torch.utils.data.Dataset):
        def __len__(self):
            return 3

        def __getitem__(self, index):
            if index == 1:
                with getattr(torch, scope_name)():
                    entered.set()
                    if not release.wait(60):
                        raise RuntimeError("training controller did not release preprocessing")
            return index

    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_cuda=1, backend_fallback="error"), forbid_backend_fallbacks():
        # Compile the exact operation before holding a worker's no-grad scope.
        warm = torch.tensor([2.0], device="cuda:0", requires_grad=True)
        (warm * warm).sum().backward()
        torch.cuda.synchronize()
        loader = torch.utils.data.DataLoader(
            Samples(), batch_size=1, num_workers=1, prefetch_factor=prefetch_factor,
            collate_fn=lambda batch: batch)
        iterator = iter(loader)
        assert next(iterator) == [0]
        try:
            entered.wait(2)
            x = torch.tensor([2.0], device="cuda:0", requires_grad=True)
            y = (x * x).sum()
            assert torch.is_grad_enabled(), "worker preprocessing disabled caller gradients"
            assert y.requires_grad
            y.backward()
            torch.cuda.synchronize()
            assert str(y.device) == str(x.grad.device) == "cuda:0"
            assert x.grad.detach().cpu().tolist() == [4.0]
        finally:
            release.set()
            # Exercise every item, including the preprocessing scope, on success or failure.
            assert list(iterator) == [[1], [2]]
        assert entered.is_set()
        assert torch.is_grad_enabled()
    assert jt.core.backend_fallback_count() - before == 0
