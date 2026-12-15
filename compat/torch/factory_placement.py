"""Constructor device defaults and metadata for factory results."""

def _factory_device(requested=None, like=None, *, constructor=True):
    """Resolve factory defaults without changing ordinary operation placement.

    Constructors honor an ambient device before any input-derived default.
    Like factories and tensor-valued operations preserve their input instead.
    """
    if requested is not None:
        return requested
    from .types import active_device_context
    context = active_device_context() if constructor else None
    if context is not None:
        return context
    return like.device if like is not None else None


def _is_meta_device(value):
    return value is not None and (getattr(value, "type", None) or str(value).split(":", 1)[0]) == "meta"


def _mark_meta_result(value, requested):
    if _is_meta_device(requested):
        value._jittor_torch_meta = True
    return value
