"""CUDA fused scalar outputs must never be materialized by a host store.

Native-only analytic graphs deliberately keep the forward output pending until
both gradient orders have been requested.  No Linear/backend-specific route is
needed to exercise the scalar seed and shared-constant lifetime.
"""
from contextlib import contextmanager
from pathlib import Path
import re
import numpy as np
import pytest
import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@contextmanager
def _runtime(device):
    if device == 'cuda' and not capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip('real CUDA runtime required')
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=int(device == 'cuda'), amp_reg=0), forbid_backend_fallbacks():
        yield
        jt.sync_all(True)
    assert jt.core.backend_fallback_count() == before


def _observe(build, tag):
    with jt.log_capture_scope(log_v=0, log_vprefix='fused_op=1000', auto_flush_ops=0) as logs:
        # The persistent version key already isolates changed kernels. Reuse
        # matching kernels across cases instead of forcing artificial rebuilds.
        with jt.profile_scope(enable_tuner=0) as profile:
            result = build()
    sources = {}
    for row in profile[1:]:
        for cell in row:
            if isinstance(cell, str) and cell.endswith('.cc') and Path(cell).is_file():
                sources[cell] = Path(cell).read_text(encoding='utf-8')
    keys = []
    for record in logs:
        message = record['msg']
        for marker in ('Jit fused op key found:', 'Jit op key not found:'):
            if marker in message:
                keys.append(message.split(marker, 1)[1].split('jit op entry:', 1)[0].strip())
    return result, sources, keys


def _without_comments_and_strings(source):
    # Preserve all braces/identifiers outside C++ comments and literals.  In
    # particular, a diagnostic string containing a store is not executable.
    return re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                  lambda match: ' ' * len(match.group()), source, flags=re.S)


def _host_bodies(source):
    code = _without_comments_and_strings(source)
    matches = list(re.finditer(r'\b(?:jittor::)?FusedOp::jit_run\s*\([^)]*\)\s*\{', code))
    bodies = []
    for match in matches:
        start = match.end()
        depth = 1
        position = start
        while position < len(code) and depth:
            depth += (code[position] == '{') - (code[position] == '}')
            position += 1
        assert depth == 0, 'unbalanced generated FusedOp host function'
        bodies.append(code[start:position - 1])
    return bodies


def _cuda_source_gate(sources, keys, require_scalar_fusion):
    assert sources, 'profiler did not expose actual generated source files'
    bodies = []
    cuda_sources = []
    for path, source in sources.items():
        if '__global__' not in source:
            continue
        cuda_sources.append(path)
        bodies.extend(_host_bodies(source))
    assert cuda_sources and bodies, 'no generated CUDA FusedOp host body was inspected'
    illegal = re.compile(r'\bop\d+_outputp\s*\[\s*0\s*\]\s*=')
    for body in bodies:
        assert not illegal.search(body), 'host code directly stores through a CUDA scalar output pointer'
    if require_scalar_fusion:
        # This is the persistent ABI discriminator, not a test-only compile
        # option.  It prevents reusing pre-fix generated shared libraries.
        assert any('JIT_scalar_materialize:2' in key for key in keys), (
            'no multi-op scalar CUDA fusion with the new persistent JIT key was exercised', keys)


def _host(value):
    return value.float32().numpy().copy()


def _analytic_graph(mode, external, scalar):
    values = np.resize(np.asarray([-1., -.5, .5, 1.], dtype=np.float32), (2, 6, 512))
    direction = np.resize(np.asarray([.25, -.5, .5, -.25], dtype=np.float32), values.shape)
    dtype = 'bfloat16' if mode == 'bf16' else 'float32'
    x = jt.array(values).cast(dtype)
    x.start_grad()
    original_dtype = str(x.dtype)
    p = x.bfloat16() if mode == 'mixed' else x
    # Scalar is used by two consumers, and may or may not remain observable
    # outside the builder.  Its pending storage is never forced here.
    def build_forward(value):
        constant = jt.array(np.float32(scalar))
        constant.stop_grad()
        y = constant * value + constant * (value * value)
        return (y, constant) if external else (y,)
    roots = build_forward(p)
    y = roots[0]
    loss = y.float32().sum()
    first = jt.grad(loss, x, retain_graph=True)
    v = jt.array(direction).cast(dtype)
    v.stop_grad()
    second = jt.grad((first * v).sum(), x)
    # Observe derivatives FIRST.  Reading y earlier masks the real failure.
    actual_first = _host(first)
    actual_second = _host(second)
    actual_y = _host(y)
    assert str(first.dtype) == original_dtype and str(second.dtype) == original_dtype
    np.testing.assert_array_equal(actual_first, scalar * (1 + 2 * values))
    np.testing.assert_array_equal(actual_second, 2 * scalar * direction)
    np.testing.assert_array_equal(actual_y, scalar * (values + values * values))
    if external:
        np.testing.assert_array_equal(_host(roots[1]).reshape(-1), np.asarray([scalar], dtype=np.float32))
    return actual_y


@pytest.mark.cuda
@pytest.mark.parametrize('mode', ['fp32', 'bf16', 'mixed'])
@pytest.mark.parametrize('external', [False, True])
def test_shared_scalar_multi_consumer_gradient_hvp_and_late_forward_fetch(mode, external):
    with _runtime('cuda'):
        all_sources, all_keys = {}, []
        for index, scalar in enumerate((1., 1.25)):
            _, sources, keys = _observe(
                lambda scalar=scalar: _analytic_graph(mode, external, scalar),
                100 + 20 * ('fp32', 'bf16', 'mixed').index(mode) + 2 * int(external) + index)
            all_sources.update(sources)
            all_keys.extend(keys)
        # A scalar can be removed by constant folding in one graph; the pair
        # must still exercise a real guarded multi-op scalar fusion overall.
        _cuda_source_gate(all_sources, all_keys, require_scalar_fusion=True)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_single_array_scalar_materializes_and_remains_observable(device):
    with _runtime(device):
        def build():
            scalar = jt.array(np.float32(1.25))
            return scalar.numpy().copy()
        value, sources, keys = _observe(build, 200 + int(device == 'cuda'))
        np.testing.assert_array_equal(value.reshape(-1), np.asarray([1.25], dtype=np.float32))
        if device == 'cuda':
            _cuda_source_gate(sources, keys, require_scalar_fusion=False)
        else:
            assert not any('JIT_scalar_materialize:2' in key for key in keys)


def test_cpu_default_multi_consumer_keeps_original_host_semantics():
    with _runtime('cpu'):
        for index, external in enumerate((False, True)):
            _, _, keys = _observe(lambda: _analytic_graph('fp32', external, 1.25), 300 + index)
            assert not any('JIT_scalar_materialize:2' in key for key in keys)
