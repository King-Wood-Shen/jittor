from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch.distributed as dist
from jittor.compat.torch.installers import distributed as impl


def test_object_scatter_singleton():
    result = [None, 'untouched']
    assert dist.scatter_object_list(result, [{'v': 2}]) is None
    assert result == [{'v': 2}, 'untouched']
    for invalid in (None, [], [1, 2]):
        with pytest.raises(ValueError):
            dist.scatter_object_list([None], invalid)


@pytest.mark.parametrize('rank', [0, 1])
@pytest.mark.parametrize('objects', [[{'v': 2}, {'v': 4}], [None, None]])
def test_object_scatter_group_rank(rank, objects):
    group = SimpleNamespace(size=2, ranks=(1, 0), rank=rank)

    def exchange(output, local, active_group):
        assert active_group is group
        assert local is (objects if rank == 1 else None)
        output[1] = objects

    with patch.object(impl, '_distributed_world_size', return_value=2), \
            patch.object(impl, '_native_all_gather_object', side_effect=exchange):
        result = ['before']
        dist.scatter_object_list(result, objects if rank == 1 else None, src=0, group=group)
        assert result == [objects[rank]]
        with pytest.raises(ValueError):
            dist.scatter_object_list(result, None, src=0, group_src=1, group=group)
