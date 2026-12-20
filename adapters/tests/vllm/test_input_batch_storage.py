from types import SimpleNamespace

import numpy as np

from jittor_adapters.vllm.buffers import _host_array_property


def test_host_field_preserves_unpaired_array_and_writes_through_paired_tensor():
    class Batch:
        field = _host_array_property("field", "field_tensor")

    batch = Batch()
    assert not hasattr(batch, "field")
    values = np.arange(3)
    batch.field = values
    assert batch.field is values

    paired = Batch()
    backing = np.zeros_like(values)
    paired.field_tensor = SimpleNamespace(data=backing)
    paired.field = values
    assert paired.field is backing
    np.testing.assert_array_equal(backing, values)
