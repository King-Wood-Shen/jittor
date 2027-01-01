"""Activation rematerialization shared by native and Torch APIs.

The function must reproduce its tensor computation from its inputs and captured
module parameters. Container structure is fixed between forward and replay.
Registered buffers are replayed on copies; other Python side effects run twice.
Reentrant replay is first-order only. Gradient-enabled native replay supports
only default contexts; Python hooks run only during the recorded forward.
"""

from contextlib import nullcontext

from jittor._core.function import Function
from ._checkpoint_capture import Capture, flatten, unflatten, structure


def _rng_snapshot():
    import jittor as jt

    jt.sync_all(True)
    cpu = jt.core.rng_state("cpu")
    if jt.flags.use_cuda and jt.compiler.has_acl:
        device = int(jt.current_device())
        return cpu, "acl", device, jt.core.rng_state("acl", device)
    if jt.flags.use_cuda:
        device = int(jt.current_device())
        backend = jt.compile_extern.get_library("curand", load=True)
        return cpu, "cuda", device, (int(backend.curand_generator_seed(device)),
                                     int(backend.curand_generator_offset(device)))
    return cpu, "cpu", 0, None


def _rng_restore(state):
    import jittor as jt

    jt.sync_all(True)
    cpu, backend, device, payload = state
    jt.core.set_rng_state("cpu", cpu)
    if backend == "acl":
        jt.core.set_rng_state("acl", payload, device)
    elif backend == "cuda":
        jt.compile_extern.get_library("curand", load=True).curand_restore_state(
            device, payload[0] & ((1 << 64) - 1), payload[1])


class _Rematerialize(Function):
    def execute(self, *values):
        import jittor as jt

        args, kwargs = unflatten(self.capture.spec, values)
        # This is a training forward, despite no_grad. Automatic inference
        # replay would retain a second graph and can replay mutable buffers.
        with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
            outputs = self.capture.function(*args, **kwargs)
            flat = []
            self.output_spec = flatten(outputs, flat, {})
            # Function.tape_together stops execute's outputs. Never lend it an
            # original input/parameter returned by an identity function.
            boundary = [output.detach() for output in flat]
            # Submit the unrecorded forward now: no Python reference to an
            # internal activation or its graph survives this boundary.
            for output in boundary:
                output.sync()
        self.output_meta = [(tuple(v.shape), str(v.dtype)) for v in flat]
        for output in boundary:
            if output.dtype.is_float():
                output.start_grad()
        return tuple(boundary)

    def grad(self, *grad_outputs):
        import jittor as jt

        if ([(value.id, value._autograd_version()) for value in self.capture.values]
                != self.input_versions):
            raise RuntimeError("checkpoint input or captured parameter was modified before backward")
        leaves = []
        for value, enabled in zip(self.capture.values, self.needs_grad):
            # A ZeRO-3 partition is owned by the registered object. The module's
            # fetch/release hooks run again during replay. A detached alias has
            # neither the partition nor its lifecycle, even with the same type.
            if (hasattr(value, "ds_id") and hasattr(value, "ds_status")
                    and hasattr(value, "ds_tensor") and callable(getattr(value, "partition", None))
                    and callable(getattr(value, "all_gather", None))
                    and any(key == value.id for _, _, key in self.capture.slots)):
                leaves.append(value)
                continue
            # Parameter operations normally return plain frontend Tensors.
            # A functional parameter binding must retain its actual subtype,
            # without invoking a constructor or copying hooks/runtime caches.
            token = jt.core._set_tensor_frontend_type(type(value))
            try:
                leaf = value.detach()
            finally:
                jt.core._reset_tensor_frontend_type(token)
            leaf.start_grad() if enabled else leaf.stop_grad()
            leaves.append(leaf)
        current_rng = _rng_snapshot() if self.preserve_rng_state else None
        try:
            if self.preserve_rng_state:
                _rng_restore(self.rng_before)
            with jt.enable_grad(), jt.flag_scope(auto_graph_replay=0, **self.amp_flags), self.context_fn(), self.capture.replay(leaves) as fn:
                args, kwargs = unflatten(self.capture.spec, leaves)
                outputs = fn(*args, **kwargs)
                flat = []
                spec = flatten(outputs, flat, {})
                if structure(spec) != structure(self.output_spec):
                    raise RuntimeError("checkpoint replay changed the output container structure")
                if [(tuple(v.shape), str(v.dtype)) for v in flat] != self.output_meta:
                    raise RuntimeError("checkpoint replay changed output shapes or dtypes")
                terms = [(out * grad.detach()).sum() for out, grad in zip(flat, grad_outputs)
                         if grad is not None and out.dtype.is_float() and not out.is_stop_grad()]
                if not terms:
                    raise RuntimeError("checkpoint replay has no differentiable output")
                loss = terms[0]
                for term in terms[1:]:
                    loss = loss + term
                indices = [i for i, enabled in enumerate(self.needs_grad) if enabled]
                # Missing (unused) captures are ordinary zero derivatives, not
                # parameters to accumulate into as a side effect of this VJP.
                # AMP applies to the replayed forward, not reverse operators
                # built for its VJP. Preserve replay autocast and disable Jittor
                # AMP flags only for grad_optional's graph construction.
                with jt.flag_scope(amp_reg=jt.amp_flags.disabled, auto_mixed_precision_level=0):
                    computed = self.grad_optional(loss, [leaves[i] for i in indices], False)
                result = [None] * len(leaves)
                for index, gradient in zip(indices, computed):
                    if gradient is not None:
                        gradient.sync()
                        gradient._set_first_order_only()
                    result[index] = gradient
                return tuple(result)
        finally:
            if self.preserve_rng_state:
                _rng_restore(current_rng)


def checkpoint(function, *args, use_reentrant=True, preserve_rng_state=True,
               context_fn=None, **kwargs):
    """Checkpoint a callable using Python replay or native graph replay.

    Differentiable tensors in nested positional/keyword arguments, bound or
    closure-captured modules and Python function tensor captures are taped once
    per unique tensor. ``context_fn`` optionally creates a fresh context manager
    for each backward replay (e.g. a frontend's autocast context).

    With ``use_reentrant=False``, forward records the gradient-enabled native
    graph once, releases owned intermediate storage, and backward reexecutes
    its original producers. This path supports only the default context.
    """
    return _checkpoint_impl(function, args, kwargs, use_reentrant=use_reentrant,
                            preserve_rng_state=preserve_rng_state, context_fn=context_fn)


def _checkpoint_impl(function, args, kwargs, *, use_reentrant=True,
                     preserve_rng_state=True, context_fn=None, grad_optional=None):
    """Internal replay entry with an explicit per-instance backward policy."""
    import jittor as jt

    if use_reentrant is False:
        if context_fn is not None:
            raise NotImplementedError("native graph checkpoint supports only the default context")
        from ._checkpoint_recorded import recorded_checkpoint
        return recorded_checkpoint(function, *args, preserve_rng_state=preserve_rng_state, **kwargs)
    if jt.flags.no_grad:
        return function(*args, **kwargs)
    capture = Capture(function, args, kwargs)
    needs_grad = [value.dtype.is_float() and bool(value.requires_grad) for value in capture.values]
    if not any(needs_grad):
        return function(*args, **kwargs)
    capture.prepare_buffers()
    op = _Rematerialize()
    op.capture = capture
    op.grad_optional = grad_optional or jt.core.grad_optional
    op.needs_grad = needs_grad
    op.input_versions = [(value.id, value._autograd_version()) for value in capture.values]
    op.context_fn = context_fn or nullcontext
    op.preserve_rng_state = bool(preserve_rng_state)
    op.rng_before = _rng_snapshot() if preserve_rng_state else None
    op.amp_flags = {key: int(getattr(jt.flags, key))
                    for key in ("amp_reg", "auto_mixed_precision_level")}
    ctx = op._new_call_context()
    flat = ctx._run_call(*capture.values)
    return unflatten(ctx.output_spec, flat)


__all__ = ["checkpoint"]
