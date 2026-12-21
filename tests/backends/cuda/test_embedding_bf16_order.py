"""Check repeated IDs within and across CUDA reduction groups."""
import numpy as np
import pytest
from _helpers import capability
from _helpers.precision_reference import round_bfloat16


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_bf16_embedding_order(dtype):
    import jittor as jt
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    from jittor._runtime.dispatch import select_kernel

    rng = np.random.RandomState(781)
    ids = rng.randint(0, 11, 70).astype(dtype)
    dy = round_bfloat16(rng.normal(size=(70, 65)).astype(np.float32))
    expected = np.zeros((13, 65), dtype=np.float32)
    for pos in range(0, len(ids), 32):
        group = np.zeros_like(expected)
        np.add.at(group, ids[pos:pos+32], dy[pos:pos+32])
        expected = round_bfloat16(expected + round_bfloat16(group))
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        x = jt.array(ids.reshape(2, 35)).cast(dtype).to_device(0).stop_grad()
        w = jt.array(rng.normal(size=expected.shape).astype(np.float32)).bfloat16().to_device(0).start_grad()
        w.sync()
        x.sync()
        assert select_kernel("nn.embedding", x, w, None, None, 2., False, False) is not None
        assert select_kernel("nn.embedding", x, w, 0, None, 2., False, False) is None
        value = jt.nn.embedding(x, w)
        np.testing.assert_array_equal(value.float32().numpy(), w.float32().numpy()[ids.reshape(2, 35)])
        seed = jt.array(dy.reshape(2, 35, 65)).bfloat16().start_grad()
        grad = jt.grad((value * seed).float32().sum(), w, retain_graph=True)
        np.testing.assert_array_equal(grad.float32().numpy(), expected)
        mixed = jt.grad(grad.float32().sum(), seed)
        np.testing.assert_array_equal(mixed.float32().numpy(), np.ones((2, 35, 65)))
    assert jt.core.backend_fallback_count() == initial
