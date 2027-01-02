"""Boundary policies for PyTorch-style native extensions."""

from contextlib import contextmanager


_CPU_STORAGE_BORROW = "_jittor_torch_ext_cpu_storage_borrow"
_MISSING = object()


@contextmanager
def borrow_cpu_extension_storage(*, read=(), write=()):
    """Lend dense CPU storage for a synchronous native extension call.

    The extension may read every supplied tensor and write bytes only to
    tensors listed in `write`. It must keep each tensor's storage and shape.
    """
    import jittor as jt

    written = {id(tensor): tensor for tensor in write}
    borrowed = {id(tensor): tensor for tensor in read}
    borrowed.update(written)
    for tensor in borrowed.values():
        if not isinstance(tensor, jt.Var) or not tensor.is_cpu or not tensor.is_contiguous():
            raise ValueError("Native storage borrowing requires contiguous CPU tensors")

    saved = []
    try:
        jt.sync_all()
        with jt.no_grad():
            for tensor in written.values():
                # Record the shared storage's write version without moving any bytes.
                tensor._copy_into(tensor, sync_src=False)
        for tensor in borrowed.values():
            saved.append((tensor, getattr(tensor, _CPU_STORAGE_BORROW, _MISSING)))
            setattr(tensor, _CPU_STORAGE_BORROW, True)
        pointers = {key: tensor.data_ptr() for key, tensor in borrowed.items()}
        yield
        for key, tensor in borrowed.items():
            if (getattr(tensor, _CPU_STORAGE_BORROW, None) is not True
                    or not tensor.is_cpu or not tensor.is_contiguous()
                    or tensor.data_ptr() != pointers[key]):
                raise RuntimeError("CPU extension changed borrowed tensor or storage")
    finally:
        for tensor, previous in reversed(saved):
            if previous is _MISSING:
                delattr(tensor, _CPU_STORAGE_BORROW)
            else:
                setattr(tensor, _CPU_STORAGE_BORROW, previous)
