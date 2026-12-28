"""Explicit native mathematical delegates for the independent Torch frontend.

Each exported operation is a stable module object. Its implementation remains
the native backend's function, executed under the frontend's result-type and
autograd policy. Native-only utilities are not exposed through missing reads.
"""
from .api_delegates import bind_delegates
from .context import get_install_context
from .frontend import tensor_frontend
from .fidelity import Fidelity, register_fidelity
from jittor._core.dtypes import dtype_name as _dtype_name


_NATIVE_NAMES = (
    "acos", "acosh", "arccos", "arccosh", "arcsin", "arcsinh", "arctan",
    "arctan2", "arctanh", "asin", "asinh", "atan", "atan2", "atanh",
    "atleast_1d", "atleast_2d", "atleast_3d", "baddbmm", "bitwise_and",
    "bitwise_not", "bitwise_or", "bitwise_xor", "block_diag", "bmm",
    "cartesian_prod", "ceil", "chunk", "cos", "cosh", "cross", "ctc_loss",
    "cummax", "cummin", "deg2rad", "detach", "diag", "digamma",
    "einsum", "erf", "erfinv", "exp", "expm1", "flatten", "flip",
    "floor", "floor_divide", "fmod", "gather", "greater", "greater_equal", "histc",
    "hypot", "igamma", "index_add", "index_fill", "isfinite", "isinf",
    "isnan", "isneginf", "isposinf", "kthvalue", "less", "less_equal",
    "lgamma", "log", "log2", "logical_and", "logical_not", "logical_or",
    "logical_xor", "matmul", "maximum", "mean", "meshgrid", "minimum",
    "mul", "multiply", "negative", "permute", "pow", "prod", "rad2deg",
    "reshape", "roll", "round", "rsqrt", "scatter", "scatter_add",
    "scatter_reduce", "searchsorted", "sigmoid", "sin", "sinc", "sinh", "split",
    "sqrt", "squeeze", "sub", "subtract", "t", "tan", "tanh", "transpose",
    "unbind", "unique", "unique_consecutive", "unsqueeze",
)

_NATIVE_MODULE_NAMES = {
    "fft": ("fft", "ifft", "fft2", "ifft2", "fftn", "ifftn", "rfft", "irfft",
            "fftshift", "ifftshift", "fftfreq", "rfftfreq"),
    "linalg": ("svd", "svdvals", "eig", "eigh", "eigvalsh", "inv", "inv_ex", "pinv",
               "matrix_power", "matrix_rank", "matrix_norm", "vector_norm", "norm",
               "cond", "det", "slogdet", "cholesky", "solve", "qr"),
}


def _write_math_out(source, result, out):
    """Write through a caller-owned output, including a retained view."""
    import jittor
    from .installers.core import can_cast
    if not jittor.flags.no_grad and (source.requires_grad or out.requires_grad):
        raise RuntimeError("out= operations do not support automatic differentiation")
    if source.device != out.device:
        raise RuntimeError("input and out must be on the same device")
    if not can_cast(result.dtype, out.dtype):
        raise RuntimeError("result cannot be cast to the output dtype")
    if tuple(out.shape) != tuple(result.shape):
        out.assign(result.cast(_dtype_name(out.dtype)))
    else:
        out.copy_(result)
    return out


def _matrix_out(left, right, result, out):
    """Validate both operands before writing a matrix product to its destination."""
    import jittor
    if not jittor.flags.no_grad and right.requires_grad:
        raise RuntimeError("out= operations do not support automatic differentiation")
    if _dtype_name(result.dtype) != _dtype_name(out.dtype):
        raise RuntimeError("matrix product and out must have the same dtype")
    return _write_math_out(left, result, out)


def _matmul(implementation, input, other, *, out):
    result = implementation(input, other)
    if out is None:
        return result
    return _matrix_out(input, other, result, out)


def _mean_out(input, dim=None, keepdim=False, *, dtype=None, out):
    from .types import _dtype_to_str
    target = _dtype_name(out.dtype)
    if dtype is not None and _dtype_to_str(dtype) != target:
        raise RuntimeError("mean: dtype must match out dtype")
    if not target.startswith(("float", "bfloat", "complex")):
        raise RuntimeError("mean: out must have a floating point or complex dtype")
    value = input if _dtype_name(input.dtype) == target else input.cast(target)
    result = value.mean(dim=dim, keepdim=keepdim)
    return _write_math_out(input, result, out)


class NativeOperation:
    """An installation-independent identity for one native mathematical API."""

    def __init__(self, name):
        self._operation_key = name
        self.__name__ = self.__qualname__ = name.replace(".", "_")
        self.__module__ = __name__
        self.__doc__ = "Native %s under the active Torch frontend policy." % name

    #: Where torch's default differs from the native one. ``linalg.svd``
    #: returns the full decomposition unless asked otherwise; jittor's returns
    #: the thin one. Forwarding without this, ``torch.linalg.svd(B)`` on a
    #: 5x3 input answered with a (5,3) ``U`` where torch and numpy both give
    #: (5,5) -- a quietly different answer, not an error.
    _TORCH_DEFAULTS = {"linalg.svd": {"full_matrices": True}}

    def __call__(self, *args, **kwargs):
        import jittor
        context = get_install_context(jittor)
        implementation = context.state["native_torch_operations"][self._operation_key]
        promoted_integer_sqrt = False
        # Torch promotes integer sqrt inputs to the default floating dtype.
        # Jittor's native unary inference promotes int64 to float64, which
        # changes scalar-derived bounds (for example NEFTune's alpha/sqrt(dim)).
        if self._operation_key == "sqrt" and args:
            value = args[0]
            if isinstance(value, context.state["Var"]):
                dtype = _dtype_name(value.dtype)
                if dtype in {"bool", "int8", "int16", "int32", "int64",
                             "uint8", "uint16", "uint32", "uint64"}:
                    promoted_integer_sqrt = True
                    args = (value.cast("float32"), *args[1:])
        defaults = self._TORCH_DEFAULTS.get(self._operation_key)
        if defaults:
            kwargs = dict(kwargs)
            for name, value in defaults.items():
                kwargs.setdefault(name, value)
        device = None
        if self._operation_key in ("fft.fftfreq", "fft.rfftfreq"):
            kwargs = dict(kwargs)
            device = kwargs.pop("device", None)
        # Integer sqrt promotion produces a float32 value even inside a
        # float16 autocast region.  Jittor's amp_reg is a global dtype
        # inference bias, so the explicit cast above alone is insufficient:
        # the sqrt op would otherwise be inferred back to float16.  Scope the
        # native op to AMP's prefer-float32 register for this promoted case.
        # Run boundaries and counts are scratch tensors belonging to the
        # input, even when the factory default is on another device.
        like = None
        if self._operation_key == "unique_consecutive":
            like = args[0] if args else kwargs.get("input")
        with tensor_frontend(context.state["Var"], device=device, like=like):
            if isinstance(implementation, type) and issubclass(implementation, context.native_backend.Function):
                implementation = implementation()
            if self._operation_key == "matmul" and "out" in kwargs:
                return _matmul(implementation, *args, **kwargs)
            if self._operation_key == "mean" and kwargs.get("out") is not None:
                return _mean_out(*args, **kwargs)
            if promoted_integer_sqrt:
                with jittor.flag_scope(amp_reg=1):
                    return implementation(*args, **kwargs)
            return implementation(*args, **kwargs)

    def __reduce__(self):
        return operation, (self._operation_key,)


_OPERATIONS = {name: NativeOperation(name) for name in _NATIVE_NAMES}
_OPERATIONS.update((module + "." + name, NativeOperation(module + "." + name))
                   for module, names in _NATIVE_MODULE_NAMES.items() for name in names)
globals().update((value.__name__, value) for value in _OPERATIONS.values())


def operation(name):
    return _OPERATIONS[name]


def install(context):
    """Fill declared native-backed APIs, then close the bootstrap-only fallback."""
    from .namespace import TorchNamespace
    target = context.target_namespace
    if not isinstance(target, TorchNamespace):
        return
    delegates = dict(context.state.get("native_torch_operations", {}))
    for name in _NATIVE_NAMES:
        if name in vars(target):
            continue
        implementation = getattr(context.native_backend, name, None)
        if callable(implementation):
            delegates[name] = implementation
            api = _OPERATIONS[name]
            setattr(target, name, api)
            register_fidelity("torch." + name, api, Fidelity.APPROXIMATE,
                              "Native mathematics with frontend result types; native signatures, dtype and edge-case limitations apply")
    for module_name, names in _NATIVE_MODULE_NAMES.items():
        target_module = vars(target).get(module_name)
        native_module = getattr(context.native_backend, module_name, None)
        if target_module is None or native_module is None:
            continue
        if target_module is native_module:
            raise RuntimeError("independent Torch module aliases native " + module_name)
        for name in names:
            implementation = getattr(native_module, name, None)
            if not callable(implementation):
                continue
            key = module_name + "." + name
            api = _OPERATIONS[key]
            existing = vars(target_module).get(name)
            if existing is not None and existing is not implementation and existing is not api:
                continue
            delegates[key] = implementation
            setattr(target_module, name, api)
            register_fidelity("torch." + key, api, Fidelity.APPROXIMATE,
                              "Shared native implementation in an owned module and frontend scope; native dtype/backend limitations remain")
    bind_delegates(context, "native_torch_operations", delegates)
    # Version identity must not fall through to the backend after publication.
    if "__version__" not in vars(target):
        target.__version__ = getattr(target, "__jittor_version__", "")
    target.__all__ = tuple(sorted(name for name in vars(target) if not name.startswith("_")))
    target._seal()


__all__ = [*_NATIVE_NAMES, "NativeOperation", "operation", "install"]
