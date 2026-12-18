import pytest
import torch


def test_registered_cache_tree():
    from torch.fx._pytree import register_pytree_flatten_spec, tree_flatten_spec

    class Cache:
        def __init__(self, key, value):
            self.key = key
            self.value = value

    device = "cuda" if torch.cuda.is_available() else "cpu"
    key, value = torch.ones(2, device=device), torch.zeros(2, device=device)
    torch.utils._pytree.register_pytree_node(
        Cache, lambda x: ([x.key, x.value], None), lambda xs, ctx: Cache(*xs))
    register_pytree_flatten_spec(Cache, lambda x, spec: [x.key, x.value],
                                 lambda x, spec: isinstance(x, Cache))
    assert torch.fx._pytree.tree_flatten_spec is tree_flatten_spec
    _, spec = torch.utils._pytree.tree_flatten({"kv": [Cache(key, value)], "tail": key})
    parts = tree_flatten_spec({"tail": value, "kv": [Cache(value, key)]}, spec, True)
    assert len(parts) == 3 and parts[0] is value and parts[1] is key and parts[2] is value
    with pytest.raises(RuntimeError):
        tree_flatten_spec({"kv": [None], "tail": key}, spec, True)
