"""A ``device="meta"`` factory argument is observable on the result.

Transformers' meta-state-dict path asks for metadata-only tensors through the
factory argument as well as through ``with torch.device("meta")``. Jittor has
no meta backend, so the result is really allocated on the host and reports
``meta`` through the same mark the context uses; it must not silently claim a
CPU identity.
"""

import concurrent.futures

import pytest
import torch


def test_factory_meta_argument_reports_meta():
    value = torch.empty((2, 3), device="meta")
    assert value.device.type == "meta"
    assert value.is_meta
    assert tuple(value.shape) == (2, 3)


def test_meta_factory_result_does_not_leak_into_later_factories():
    assert torch.zeros(4, device="meta").device.type == "meta"
    assert torch.zeros(4).device.type == "cpu"


@pytest.mark.parametrize("name,args", [
    ("tensor", ([],)), ("empty", ((2, 3),)), ("zeros", ((2, 3),)),
    ("ones", ((2, 3),)), ("full", ((2, 3), 2)), ("arange", (4,)),
    ("linspace", (0, 1, 4)), ("rand", ((2, 3),)), ("randn", ((2, 3),)),
    ("randint", (0, 4, (2, 3))), ("randperm", (4,)), ("eye", (3,)),
    ("empty_strided", ((2, 3), (3, 1))), ("triu_indices", (3, 4)),
])
def test_constructor_context_results_stay_meta_after_exit(name, args):
    with torch.device("meta"):
        result = getattr(torch, name)(*args)
        assert result.device.type == "meta"
    assert result.device.type == "meta"
    assert result.is_meta


@pytest.mark.parametrize("name", ["tensor", "as_tensor"])
def test_tensor_input_constructor_context_does_not_relabel_input(name):
    source = torch.tensor([2., 3.], device="cpu")
    with torch.device("meta"):
        result = getattr(torch, name)(source)
        explicit_cpu = getattr(torch, name)(source, device="cpu")
        assert source.device.type == explicit_cpu.device.type == "cpu"
        assert result is not source and result.is_meta
    assert source.device.type == "cpu" and not source.is_meta
    assert result.is_meta
    assert source.tolist() == [2., 3.]
    with pytest.raises(NotImplementedError, match="meta"):
        getattr(torch, name)(result, device="cpu")


@pytest.mark.parametrize("name", ["empty_like", "zeros_like", "ones_like", "full_like", "rand_like", "randn_like", "randint_like"])
def test_like_inherits_input_device_and_explicit_device_wins(name):
    real = torch.tensor([2., 3.], device="cpu")
    meta = torch.empty_like(real, device="meta")
    options = {"fill_value": 2} if name == "full_like" else {"low": 0, "high": 4} if name == "randint_like" else {}
    factory = getattr(torch, name)
    with torch.device("meta"):
        from_real = factory(real, **options)
        from_meta = factory(meta, **options)
        explicit_cpu = factory(meta, device="cpu", **options)
        assert from_real.device.type == explicit_cpu.device.type == "cpu"
        assert from_meta.is_meta
    assert from_meta.is_meta and not real.is_meta


def test_meta_context_nesting_exception_and_thread_isolation():
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="leave inner context"):
            with torch.device("meta"):
                assert torch.tensor([]).is_meta
                assert pool.submit(lambda: str(torch.tensor([]).device)).result() == "cpu"
                with torch.device("cpu"):
                    assert torch.tensor([]).device.type == "cpu"
                assert torch.tensor([]).is_meta
                raise RuntimeError("leave inner context")
    assert torch.tensor([]).device.type == "cpu"


def test_arange_tensor_bound_uses_constructor_context_before_bound_device():
    bound = torch.tensor(4, device="cpu")
    with torch.device("meta"):
        result = torch.arange(bound)
    assert result.is_meta and not bound.is_meta
    assert tuple(result.shape) == (4,)


def test_meta_context_does_not_relocate_existing_cpu_module_inputs():
    layer = torch.nn.Linear(3, 2, device="cpu")
    source = torch.ones((2, 3), device="cpu")
    with torch.device("meta"):
        result = layer(source)
        identity = torch.nn.Identity()(source)
    assert result.device.type == identity.device.type == source.device.type == "cpu"


def test_ordinary_forward_scope_ignores_only_ambient_meta_placement():
    if not hasattr(torch, "_torch_compat_install_context"):
        pytest.skip("facade placement resolver contract")
    import jittor as jt
    from jittor.compat.torch.frontend import _placement_request
    with torch.device("meta"):
        assert _placement_request(jt, None, None, False) is None
        assert _placement_request(jt, None, None, True) == (0, 0)
        assert _placement_request(jt, "cpu", None, False) == (0, 0)


@pytest.mark.cuda
def test_meta_context_preserves_real_cuda_linear_and_kwargs_inputs():
    if not torch.cuda.is_available():
        pytest.skip("real CUDA device required")

    class Keywords(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(3, 2, device="cuda:0")

        def forward(self, *, payload):
            hidden = self.layer(payload["value"])
            # Allocate in the outer kwargs-only scope after the child scope
            # restores, so the child cannot mask a wrong outer CPU placement.
            return torch.cat([hidden, hidden], dim=-1)

    model = Keywords()
    source = torch.ones((2, 3), device="cuda:0")
    expected = model(payload={"value": source}).detach().cpu()
    # Exercise both first and warm Module dispatch with no positional Tensor.
    with torch.device("meta"):
        explicit_cuda = torch.ones((2, 3), device="cuda:0")
        assert explicit_cuda.device.type == "cuda" and not explicit_cuda.is_meta
        for constructor in (torch.tensor, torch.as_tensor):
            meta_copy = constructor(source)
            assert meta_copy.is_meta and source.device.type == "cuda" and not source.is_meta
        meta = torch.empty_like(source, device="meta")
        real_like = torch.ones_like(meta, device="cuda:0")
        assert real_like.device.type == "cuda" and not real_like.is_meta
        for _ in range(2):
            actual = model(payload={"value": source})
            assert actual.device.type == source.device.type == "cuda"
            torch.testing.assert_close(actual.detach().cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("name", ["tensor", "as_tensor"])
def test_native_var_input_does_not_require_facade_meta_attributes(name):
    if not hasattr(torch, "_torch_compat_install_context"):
        pytest.skip("Jittor native Var interoperation contract")
    import jittor as jt
    source = jt.array([2., 3.], dtype="float64")
    factory = getattr(torch, name)
    real = factory(source)
    assert type(real) is torch.Tensor and not real.is_meta
    assert real.dtype == torch.float64
    assert real.tolist() == [2., 3.]
    with torch.device("meta"):
        meta = factory(source)
        explicit = factory(source, device="cpu")
    assert meta.is_meta and not explicit.is_meta
    assert explicit.tolist() == [2., 3.]
    assert not hasattr(source, "is_meta")
    assert source.numpy().tolist() == [2., 3.]


def test_meta_module_float_preserves_device_and_integer_buffers():
    m = torch.nn.Module()
    m.weight = torch.nn.Parameter(torch.empty((2, 3), device="meta", dtype=torch.bfloat16))
    m.tied = m.weight
    m.register_buffer("ids", torch.empty((2,), device="meta", dtype=torch.int64))
    assert m.float() is m
    assert m.weight is m.tied and m.weight.requires_grad
    assert m.weight.is_meta and m.weight.dtype == torch.float32
    assert tuple(m.weight.shape) == (2, 3)
    assert m.ids.is_meta and m.ids.dtype == torch.int64
    assert m.to(dtype=torch.bfloat16).weight.dtype == torch.bfloat16
    with pytest.raises(NotImplementedError):
        m.to("cuda")
