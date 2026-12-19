"""Real CUDA contracts for the contiguous F32 dropout protocol only."""
import struct
import numpy as np
import pytest
import torch
import jittor as jt

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA")


def values(x):
    return x.detach().cpu().numpy().copy()


def philox_reference(n,seed,p):
    # All tested n <=256: one block and one uniform4 call per participating thread.
    tid = np.arange(256,dtype=np.uint64)
    a=np.zeros_like(tid)
    b=np.zeros_like(tid)
    c=tid.copy()
    d=np.zeros_like(tid)
    k0=np.uint64(seed & 0xffffffff)
    k1=np.uint64(seed >> 32)
    m=np.uint64(0xffffffff)
    for _ in range(10):
        x=a*np.uint64(0xd2511f53)
        z=c*np.uint64(0xcd9e8d57)
        a,b,c,d=((z>>np.uint64(32))^b^k0)&m,z&m,((x>>np.uint64(32))^d^k1)&m,x&m
        k0=(k0+np.uint64(0x9e3779b9))&m
        k1=(k1+np.uint64(0xbb67ae85))&m
    words=np.stack([a,b,c,d],axis=1).astype(np.uint32)
    vector=4 if n%4==0 else 2 if n%2==0 else 1
    if vector>1:
        raw=words[:,:vector].reshape(-1)[:n]
    else:
        raw=words.T.reshape(-1)[:n]
    uniform=raw.astype(np.float32)*np.float32(2.**-32)+np.float32(2.**-33)
    keep=np.float32(1-p)
    return (uniform<keep).astype(np.float32)*np.float32(1./float(keep))


@pytest.mark.parametrize("n",[1,2,7,30,31,32,33,128,255,256])
@pytest.mark.parametrize("p",[.05,.5])
def test_actual_mask_matches_fixed_philox_recipe(n,p):
    torch.cuda.manual_seed(42)
    x=torch.ones(n,device="cuda",dtype=torch.float32)
    actual=values(torch.nn.functional.dropout(x,p=p,training=True))
    expected=philox_reference(n,42,p)
    np.testing.assert_array_equal(actual.view(np.uint32),expected.view(np.uint32))
    state=torch.cuda.get_rng_state().numpy().tobytes()
    assert state==b"JTCURAND"+struct.pack("<IQq",2,42,4)


def test_mixed_global_draws_restore_real_framework_stream():
    torch.cuda.manual_seed(729)
    values(torch.rand(37,device="cuda"))
    state=torch.cuda.get_rng_state()
    def continuation():
        a=values(torch.nn.functional.dropout(torch.ones(1026,device="cuda"),p=.05))
        b=values(torch.randn(42,device="cuda"))
        c=values(torch.rand(39,device="cuda"))
        return a,b,c,torch.cuda.get_rng_state().numpy().copy()
    expected=continuation()
    torch.cuda.set_rng_state(state)
    for actual,wanted in zip(continuation(),expected):
        np.testing.assert_array_equal(actual,wanted)


def test_backward_reuses_mask_without_consuming_rng():
    torch.cuda.manual_seed(53)
    x=torch.ones(128,device="cuda",requires_grad=True)
    y=torch.nn.functional.dropout(x,p=.5)
    expected=values(y)
    state=torch.cuda.get_rng_state().numpy().copy()
    y.sum().backward()
    np.testing.assert_array_equal(values(x.grad),expected)
    np.testing.assert_array_equal(torch.cuda.get_rng_state().numpy(),state)


@pytest.mark.parametrize("reentrant",[False,True])
def test_checkpoint_preserves_dropout_span_and_outer_rng(reentrant):
    from torch.utils.checkpoint import checkpoint
    torch.cuda.manual_seed(71)
    x=torch.ones(128,device="cuda",requires_grad=True)
    before=torch.cuda.get_rng_state()
    y=checkpoint(lambda z:torch.nn.functional.dropout(z,p=.5),x,
                 use_reentrant=reentrant,preserve_rng_state=True)
    expected=values(y)
    after=torch.cuda.get_rng_state().numpy().copy()
    y.sum().backward()
    np.testing.assert_array_equal(values(x.grad),expected)
    np.testing.assert_array_equal(torch.cuda.get_rng_state().numpy(),after)
    torch.cuda.set_rng_state(before)
    replay=values(torch.nn.functional.dropout(torch.ones(128,device="cuda"),p=.5))
    np.testing.assert_array_equal(replay,expected)


def test_reverse_read_order_keeps_call_ordered_spans():
    x=torch.ones(128,device="cuda",dtype=torch.float32)
    torch.cuda.manual_seed(93)
    expected_a=values(torch.nn.functional.dropout(x,p=.5))
    expected_b=values(torch.nn.functional.dropout(x,p=.5))
    expected_state=torch.cuda.get_rng_state().numpy().copy()
    torch.cuda.manual_seed(93)
    a=torch.nn.functional.dropout(x,p=.5)
    b=torch.nn.functional.dropout(x,p=.5)
    np.testing.assert_array_equal(values(b),expected_b)
    np.testing.assert_array_equal(values(a),expected_a)
    np.testing.assert_array_equal(torch.cuda.get_rng_state().numpy(),expected_state)


def test_same_graph_consumption_does_not_reorder_spans():
    x=torch.ones(128,device="cuda",dtype=torch.float32)
    torch.cuda.manual_seed(97)
    aa=values(torch.nn.functional.dropout(x,p=.5))
    bb=values(torch.nn.functional.dropout(x,p=.5))
    torch.cuda.manual_seed(97)
    a=torch.nn.functional.dropout(x,p=.5)
    b=torch.nn.functional.dropout(x,p=.5)
    combined=values(3*b+a)
    np.testing.assert_array_equal(combined,3*bb+aa)


def test_unused_draw_and_get_state_do_not_lose_or_double_span():
    x=torch.ones(128,device="cuda",dtype=torch.float32)
    torch.cuda.manual_seed(101)
    unused=torch.nn.functional.dropout(x,p=.5)
    before_read=torch.cuda.get_rng_state().numpy().tobytes()
    assert before_read==b"JTCURAND"+struct.pack("<IQq",2,101,4)
    del unused
    state=torch.cuda.get_rng_state()
    expected=values(torch.nn.functional.dropout(x,p=.5))
    torch.cuda.set_rng_state(state)
    np.testing.assert_array_equal(values(torch.nn.functional.dropout(x,p=.5)),expected)


def test_storage_offset_vector_selection_uses_original_pointer():
    base=torch.ones(260,device="cuda",dtype=torch.float32)
    x=base[1:129]
    assert x.storage_offset()==1
    assert x.data_ptr()-base.data_ptr()==4
    torch.cuda.manual_seed(107)
    first=values(torch.nn.functional.dropout(x,p=.5))
    state=torch.cuda.get_rng_state().numpy().copy()
    torch.cuda.manual_seed(107)
    second=values(torch.nn.functional.dropout(x,p=.5))
    np.testing.assert_array_equal(first,second)
    np.testing.assert_array_equal(torch.cuda.get_rng_state().numpy(),state)


def test_zero_dim_preserves_shape_and_grad_without_backward_rng():
    torch.cuda.manual_seed(113)
    x=torch.tensor(1.25,device="cuda",dtype=torch.float32,requires_grad=True)
    y=torch.nn.functional.dropout(x,p=.5)
    assert y.shape==x.shape==torch.Size([])
    observed=values(y).item()
    state=torch.cuda.get_rng_state().numpy().copy()
    y.backward()
    assert values(x.grad).item()==observed/1.25
    np.testing.assert_array_equal(torch.cuda.get_rng_state().numpy(),state)


def test_finite_and_nonfinite_scale_semantics_keep_signed_zero():
    torch.cuda.manual_seed(42)
    raw=np.array([-0.,0.,float("nan"),float("inf"),-float("inf"),1.,-1.,2.],dtype=np.float32)
    x=torch.tensor(raw,device="cuda")
    actual=values(torch.nn.functional.dropout(x,p=.5))
    with np.errstate(invalid="ignore"):
        expected=raw*philox_reference(8,42,.5)
    np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
    np.testing.assert_array_equal(np.isposinf(actual),np.isposinf(expected))
    np.testing.assert_array_equal(np.isneginf(actual),np.isneginf(expected))
    finite=np.isfinite(expected)
    np.testing.assert_array_equal(actual[finite].view(np.uint32),expected[finite].view(np.uint32))


def test_cudnn_attention_probe_preserves_dropout_stream():
    from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as attention

    if attention._library() is None:
        pytest.skip("requires cuDNN frontend")
    attention._supported_shapes.clear()
    torch.cuda.manual_seed(42)
    x = torch.ones((2, 63, 896), device="cuda", dtype=torch.float32)

    def draw():
        return values(torch.nn.functional.dropout(x, p=.05, training=True))

    before = torch.cuda.get_rng_state()
    expected = draw()
    after = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(before)
    attention._warn_if_unusable()
    assert attention._supported_shapes
    np.testing.assert_array_equal(values(torch.cuda.get_rng_state()), values(before))
    np.testing.assert_array_equal(draw(), expected)
    np.testing.assert_array_equal(values(torch.cuda.get_rng_state()), values(after))
