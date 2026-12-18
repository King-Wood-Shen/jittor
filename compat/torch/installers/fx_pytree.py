"""Spec-guided FX flattening with a registry local to the Torch installation."""
from types import ModuleType


def make_fx_pytree():
    from .utilities import LeafSpec

    module = ModuleType("torch.fx._pytree")
    handlers = {}

    def register_pytree_flatten_spec(cls, flatten_fn_spec, flatten_fn_exact_match_spec=None):
        handlers[cls] = (flatten_fn_spec, flatten_fn_exact_match_spec)

    def tree_flatten_spec(pytree, spec, exact_structural_match=False):
        if isinstance(spec, LeafSpec):
            return [pytree]
        children = spec.children_specs
        if spec.type in handlers:
            flatten, matches = handlers[spec.type]
            if exact_structural_match and matches is not None and not matches(pytree, spec):
                raise RuntimeError("Input does not match the registered TreeSpec")
            parts = flatten(pytree, spec)
        elif spec.type is dict:
            if exact_structural_match and len(pytree) != len(children):
                raise RuntimeError("Unexpected dictionary size for TreeSpec")
            parts = [pytree[key] for key in spec.context]
        elif spec.type in (tuple, list):
            parts = pytree
        else:
            raise RuntimeError(f"No FX flattening rule registered for {spec.type}")
        if len(parts) != len(children):
            raise RuntimeError("Unexpected child count for TreeSpec")
        return [leaf for part, child in zip(parts, children)
                for leaf in tree_flatten_spec(part, child, exact_structural_match)]

    module.register_pytree_flatten_spec = register_pytree_flatten_spec
    module.tree_flatten_spec = tree_flatten_spec
    return module
