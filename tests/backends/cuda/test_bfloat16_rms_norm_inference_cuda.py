"""CUDA BF16 inference RMS uses deterministic shape-aware FP32 mean order."""
import importlib

import numpy as np
import pytest
from _helpers import capability
from _helpers.precision_reference import round_bfloat16 as _bf16

pytestmark = pytest.mark.cuda


def _runtime():
    import jittor as jt
    if not capability.check_accelerator('cuda',backend=jt).enabled:
        pytest.skip('CUDA runtime required')
    return jt,importlib.import_module('jittor.backends.cuda.kernels.nn.rms_norm_cuda')


def _tensor(jt,value,dtype):
    result=jt.array(value).cast(dtype).to_device(0).stop_grad()
    result.sync()
    assert result.location()=='device' and result.device_id==0
    return result


def _host(value):
    value.sync()
    assert value.location()=='device' and value.device_id==0
    result=value.float32().numpy()
    assert np.isfinite(result).all()
    return result


def _native_mean_reference(values):
    """Independent scalar FP32 emulation of pinned continuous mean's tree."""
    rows,hidden=values.shape
    def floor_power(value):return 1 << (max(1,value).bit_length()-1)
    col=min(512,floor_power(hidden//4))
    height=min(min(512,floor_power(rows)),512//min(col,32))
    width=min(col,512//height)
    means=[]
    for row in values:
        square=np.multiply(row,row,dtype=np.float32)
        # Four separate strided streams per lane, then left-associated combine.
        partial=np.zeros((width,4),np.float32)
        for lane in range(width):
            for item in range(4):
                for index in range(lane*4+item,hidden,width*4):
                    partial[lane,item]=np.float32(partial[lane,item]+square[index])
        sums=((partial[:,0]+partial[:,1])+partial[:,2])+partial[:,3]
        offset=width//2
        while offset:
            sums[:offset]=sums[:offset]+sums[offset:offset*2]
            offset//=2
        means.append(np.float32(sums[0]*np.float32(1./hidden)))
    return np.array(means,np.float32)


@pytest.mark.parametrize('rows',(1,2,27,128))
@pytest.mark.parametrize('hidden',(128,896,4096))
def test_bf16_inference_shape_order_repeat_and_independent_mean(rows,hidden):
    jt,rms=_runtime()
    rng=np.random.RandomState(rows*17+hidden)
    values=_bf16(rng.normal(0,.7,(rows,hidden)))
    gamma=_bf16(rng.uniform(.3,2.,hidden))
    fallback=jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1,amp_reg=0),jt.no_grad():
        x,w=_tensor(jt,values,'bfloat16'),_tensor(jt,gamma,'bfloat16')
        outputs=[rms._rms_norm_cuda(x,w,1e-6) for _ in range(20)]
        assert all(value is not None for value in outputs)
        baseline=_host(outputs[0])
        for value in outputs:
            assert str(value.dtype).replace('torch.','')=='bfloat16'
            np.testing.assert_array_equal(_host(value),baseline)
        # Only rsqrt/narrow/affine are evaluated on GPU in this independent
        # oracle; its moments come from scalar CPU FP32 operations above.
        mean=_tensor(jt,_native_mean_reference(values),'float32')
        reference=jt.code(x.shape,'bfloat16',[x,w,mean],cuda_src=r'''
        __global__ static void reference_pointwise(
            const in0_type* x,const in1_type* w,const in2_type* m,out0_type* out,int count,int hidden) {
            int i=blockIdx.x*blockDim.x+threadIdx.x;
            if(i<count) {
                int row=i/hidden, column=i%hidden;
                float inv=rsqrtf(__fadd_rn(m[row],1e-6f));
                out0_type narrow=out0_type(__fmul_rn(float(x[i]),inv));
                out[i]=out0_type(__fmul_rn(float(narrow),float(w[column])));
            }
        }
        reference_pointwise<<<(in0->num+255)/256,256>>>(in0_p,in1_p,in2_p,out0_p,in0->num,in0_shape1);
        CHECK(0==cudaGetLastError());
        ''')
        np.testing.assert_array_equal(baseline,_host(reference))
    assert jt.core.backend_fallback_count()==fallback


@pytest.mark.parametrize('dtype,hidden',(('float16',896),('float32',896),('bfloat16',127),('bfloat16',129)))
def test_non_target_dtype_or_width_keeps_legacy_numerics(dtype,hidden):
    jt,rms=_runtime()
    rng=np.random.RandomState(254312+hidden)
    with jt.flag_scope(use_cuda=1,amp_reg=0),jt.no_grad():
        x=_tensor(jt,rng.normal(0,.4,(3,hidden)).astype(np.float32),dtype)
        w=_tensor(jt,rng.uniform(.5,1.5,hidden).astype(np.float32),dtype)
        contract=rms._rms_norm_contract(x,w,1e-6)
        h,t,warps,e=contract
        legacy=rms._RMS_NORM_SOURCE % dict(hidden_size=h,threads=t,warps=warps,epsilon=e)
        original=jt.code(x.shape,x.dtype,[x,w],cuda_src=legacy)
        actual=rms._rms_norm_cuda(x,w,1e-6)
        assert actual is not None
        np.testing.assert_array_equal(_host(actual),_host(original))


@pytest.mark.parametrize('layout',('input','gamma','offset'))
def test_python_and_native_selector_real_bf16_layout(layout):
    jt,rms=_runtime()
    from jittor._runtime.dispatch import select_kernel
    rng=np.random.RandomState(254313)
    with jt.flag_scope(use_cuda=1,amp_reg=0),jt.no_grad():
        x=_tensor(jt,_bf16(rng.normal(0,.4,(2,896))),'bfloat16')
        w=_tensor(jt,np.ones(896,np.float32),'bfloat16')
        if layout=='input':
            backing=_tensor(jt,np.repeat(_host(x),2,axis=-1),'bfloat16')
            x=backing[...,::2]
            assert not x._storage_is_contiguous()
        elif layout=='gamma':
            backing=_tensor(jt,np.ones(1792,np.float32),'bfloat16')
            w=backing[::2]
            assert not w._storage_is_contiguous()
        else:
            backing=_tensor(jt,np.concatenate((np.zeros((1,896),np.float32),_host(x))),'bfloat16')
            x=backing[1:]
            assert x._storage_is_contiguous() and x._storage_offset()==896
        supported=layout=='offset'
        assert rms._rms_norm_supported(x,w,1e-6)==supported
        assert (select_kernel('nn.rms_norm.inference',x,w,1e-6) is not None)==supported
        from jittor._runtime import dispatch
        assert dispatch._NATIVE_SELECT is jt.core._kernel_select, 'Native layout rule must execute'
        assert (rms._rms_norm_cuda(x,w,1e-6) is not None)==supported


@pytest.mark.parametrize('boundary',('input_grad','gamma_grad','autocast'))
def test_inference_autograd_and_autocast_admission_unchanged(boundary,monkeypatch):
    jt,rms=_runtime()
    from jittor._runtime.dispatch import select_kernel
    with jt.flag_scope(use_cuda=1,amp_reg=0):
        x=_tensor(jt,np.ones((2,896),np.float32),'bfloat16')
        w=_tensor(jt,np.ones(896,np.float32),'bfloat16')
        if boundary=='input_grad':x.start_grad()
        elif boundary=='gamma_grad':w.start_grad()
        else:monkeypatch.setattr(rms,'_autocast_probe',lambda:True)
        assert not rms._rms_norm_supported(x,w,1e-6)
        # The registered native rule consults Python for active AMP/grad mode.
        with jt.flag_scope(amp_reg=64 if boundary=='autocast' else 0):
            assert select_kernel('nn.rms_norm.inference',x,w,1e-6) is None


@pytest.mark.parametrize('rows,hidden', [(1, 896), (30, 2048), (17, 4096)])
def test_opt_in_fp16_inference_order(rows, hidden, monkeypatch):
    jt, rms = _runtime()
    monkeypatch.setattr(rms, '_ORDERED_FP16', True)
    rng = np.random.RandomState(rows + hidden)
    values = rng.normal(size=(rows, hidden)).astype(np.float16).astype(np.float32)
    gamma = rng.uniform(0.25, 2, hidden).astype(np.float16).astype(np.float32)
    with jt.flag_scope(use_cuda=1, amp_reg=0), jt.no_grad():
        x = _tensor(jt, values, 'float16')
        w = _tensor(jt, gamma, 'float16')
        mean = _tensor(jt, _native_mean_reference(values), 'float32')
        # The standalone jt.rsqrt uses 1/sqrt. Use CUDA rsqrtf, as in the
        # BF16 oracle, to isolate mean ordering from reciprocal rounding.
        expected = jt.code(x.shape, 'float16', [x, w, mean], cuda_src=r'''
            __global__ static void scale(
                const in0_type* x, const in1_type* w, const float* mean,
                out0_type* out, int n, int cols) {
                int i = blockIdx.x * blockDim.x + threadIdx.x;
                if (i >= n) return;
                float inv = rsqrtf(mean[i / cols] + 1e-6f);
                out0_type norm = out0_type(float(x[i]) * inv);
                out[i] = out0_type(float(norm) * float(w[i % cols]));
            }
            scale<<<(in0->num+255)/256,256>>>(in0_p,in1_p,in2_p,out0_p,in0->num,in0_shape1);
            CHECK(0 == cudaGetLastError());
        ''')
        np.testing.assert_array_equal(_host(rms._rms_norm_cuda(x, w)), _host(expected))
        backing = _tensor(jt, np.repeat(values, 2, axis=1), 'float16')
        from jittor._runtime.dispatch import select_kernel
        assert select_kernel('nn.rms_norm.inference', backing[:, ::2], w, 1e-6) is None
