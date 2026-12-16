"""Native core CPU MT owner, original sampler and state-order contracts."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pytest
import jittor as jt

REF = json.loads((Path(__file__).parent / 'fixtures/cpu_mt_native_permutations.json').read_text())


@pytest.fixture(autouse=True)
def preserve_global_cpu_state():
    state = jt.core.rng_state('cpu')
    yield
    jt.core.set_rng_state('cpu', state)


def _generator(seed=42):
    signed = seed if seed < 2**63 else seed - 2**64
    return jt.Generator('cpu', 'mt19937').manual_seed(signed)


def _perm(g, n):
    return jt.randperm(n, generator=g, algorithm='fisher_yates')


def _digest(x):
    return hashlib.sha256(np.asarray(x.numpy(), dtype='<i8').tobytes()).hexdigest()


@pytest.mark.parametrize('sample', REF['samples'], ids=lambda x: str(x['seed'])+'-'+str(x['n']))
def test_two_consecutive_permutations_match_independent_native(sample):
    with jt.flag_scope(use_cuda=0):
        g = _generator(sample['seed'])
        before = g.get_state()
        first = _perm(g, sample['n'])
        after_first = g.get_state()
        second = _perm(g, sample['n'])
        # Read in reverse order: issuance, not fetch order, owns the stream.
        assert _digest(second) == sample['second_SHA256']
        assert _digest(first) == sample['first_SHA256']
        assert g.initial_seed() & (2**64-1) == sample['seed']
        g.set_state(after_first)
        assert _digest(_perm(g, sample['n'])) == sample['second_SHA256']
        if sample['n'] <= 1:
            assert before == after_first == g.get_state()


def test_mixed_uniform_permutation_and_normal_share_one_owner():
    with jt.flag_scope(use_cuda=0):
        g = _generator()
        a = jt.random((5,), generator=g)
        p = _perm(g, 19)
        b = jt.random((5,), generator=g)
        # Raw32 uniform and integer permutation consume the same MT stream.
        np.testing.assert_array_equal(p.numpy(), [14,17,13,9,12,5,8,3,4,10,0,7,18,16,15,2,6,11,1])
        np.testing.assert_array_equal(a.numpy(), np.array([0.8822692632675171,0.9150039553642273,0.38286375999450684,0.9593056440353394,0.3904482126235962], np.float32))
        state = g.get_state()
        # No claim that normal's distribution transform equals PyTorch's.
        x = jt.random((7,), type='normal', generator=g)
        next_perm = _perm(g, 19)
        g.set_state(state)
        np.testing.assert_array_equal(jt.random((7,), type='normal', generator=g).numpy(), x.numpy())
        np.testing.assert_array_equal(_perm(g, 19).numpy(), next_perm.numpy())
        assert np.isfinite(b.numpy()).all()


def test_parameter_errors_and_corrupt_states_do_not_consume():
    with jt.flag_scope(use_cuda=0):
        g = _generator()
        state = g.get_state()
        for n,dtype in [(-1,'int64'),(1.5,'int64'),(True,'int64'),(129,'int8'),(2050,'float16'),(4,'bool')]:
            with pytest.raises((ValueError, TypeError, RuntimeError)):
                jt.randperm(n, dtype=dtype, generator=g, algorithm='fisher_yates')
            assert g.get_state() == state
        bad = state.split()
        bad[2] = str(2**32)
        for payload in [' '.join(bad), state+' 0']:
            with pytest.raises(RuntimeError):
                g.set_state(payload)
            assert g.get_state() == state
        legacy = jt.Generator('cpu').manual_seed(17)
        old = legacy.get_state()
        legacy.set_state(state)
        assert legacy.get_state() == state and legacy.cpu_engine == 'mt19937'
        legacy.set_state(old)
        assert legacy.get_state() == old and legacy.cpu_engine == 'native'
        assert g.cpu_engine == 'mt19937'


def test_mt_owners_leave_native_default_and_global_streams_unchanged():
    with jt.flag_scope(use_cuda=0):
        jt.set_seed(314)
        expected_global = jt.random((9,)).numpy().copy()
        native = jt.Generator('cpu').manual_seed(71)
        expected_native = jt.random((9,), generator=native).numpy().copy()
        jt.set_seed(314)
        native.manual_seed(71)
        _perm(_generator(111), 257)
        np.testing.assert_array_equal(jt.random((9,)).numpy(), expected_global)
        np.testing.assert_array_equal(jt.random((9,), generator=native).numpy(), expected_native)
        with pytest.raises(RuntimeError):
            jt.Generator('cuda', 'mt19937')


@pytest.mark.parametrize('seed', [0, 42, (1 << 63) + 29, (1 << 64) - 1])
def test_global_private_modes_exchange_complete_positions(seed):
    with jt.flag_scope(use_cuda=0):
        jt.core.rng_manual_seed('cpu', seed, cpu_engine='mt19937')
        assert jt.core.rng_cpu_engine() == 'mt19937'
        sample = next(row for row in REF['samples'] if row['seed'] == (seed if seed in (0,42,(1<<64)-1) else 42) and row['n'] == 19)
        if seed in (0,42,(1<<64)-1):
            assert _digest(jt.randperm(19, algorithm='fisher_yates')) == sample['first_SHA256']
        else:
            jt.random((11,)).sync()
        mt_state = jt.core.rng_state('cpu')
        assert mt_state.split()[1] == str(seed)
        private = jt.Generator('cpu').manual_seed(51)
        private.set_state(mt_state)
        assert private.cpu_engine == 'mt19937'
        assert private._get_cpu_rng_state() == mt_state
        np.testing.assert_array_equal(jt.random((17,)).numpy(),
                                      jt.random((17,), generator=private).numpy())
        assert jt.core.rng_state('cpu') == private._get_cpu_rng_state()
        # Restore a genuine legacy snapshot into both owners; no seed-only
        # conversion can produce its already-advanced exact engine position.
        legacy = jt.Generator('cpu').manual_seed(73)
        jt.random((13,), generator=legacy).sync()
        legacy_state = legacy._get_cpu_rng_state()
        private.set_state(legacy_state)
        jt.core.set_rng_state('cpu', legacy_state)
        assert private.cpu_engine == jt.core.rng_cpu_engine() == 'native'
        np.testing.assert_array_equal(jt.random((23,)).numpy(),
                                      jt.random((23,), generator=private).numpy())
        assert jt.core.rng_state('cpu') == private._get_cpu_rng_state()
        # A modeful frame can be restored again after the legacy transition.
        private.set_state(mt_state)
        jt.core.set_rng_state('cpu', mt_state)
        assert private._get_cpu_rng_state() == jt.core.rng_state('cpu') == mt_state
        assert private.initial_seed() & ((1 << 64)-1) == seed


def test_native_reseed_explicitly_restores_legacy_global_mode():
    with jt.flag_scope(use_cuda=0):
        jt.set_seed(314)
        expected = jt.random((19,)).numpy().copy()
        jt.core.rng_manual_seed('cpu', 314, cpu_engine='mt19937')
        assert jt.core.rng_cpu_engine() == 'mt19937'
        jt.set_seed(314)
        assert jt.core.rng_cpu_engine() == 'native'
        np.testing.assert_array_equal(jt.random((19,)).numpy(), expected)
        jt.core.rng_manual_seed('cpu', 314, cpu_engine='mt19937')
        jt.core._set_seed64(314)
        assert jt.core.rng_cpu_engine() == 'native'
        np.testing.assert_array_equal(jt.random((19,)).numpy(), expected)


def test_global_and_private_reject_damaged_mt_frames_atomically():
    with jt.flag_scope(use_cuda=0):
        g = _generator((1 << 64)-1)
        state = g._get_cpu_rng_state()
        jt.core.set_rng_state('cpu', state)
        words = state.split()
        bad_cursor = list(words); bad_cursor[-1] = '625'
        bad_word = list(words); bad_word[2] = str(1 << 32)
        bad_seed = list(words); bad_seed[1] = str(1 << 64)
        zero_engine = list(words); zero_engine[2:-1] = ['0'] * 624
        for payload in [' '.join(x) for x in [bad_cursor,bad_word,bad_seed,zero_engine]] + [state+' 0', ' '.join(words[:-1])]:
            for restore, snapshot in [(g.set_state,g._get_cpu_rng_state),
                                      (lambda v:jt.core.set_rng_state('cpu',v), lambda:jt.core.rng_state('cpu'))]:
                with pytest.raises((RuntimeError, ValueError)):
                    restore(payload)
                assert snapshot() == state


def test_bfloat16_permutation_uses_native_cast_without_artificial_precision_limit():
    from _helpers.precision_reference import round_bfloat16
    with jt.flag_scope(use_cuda=0, amp_reg=0):
        g = _generator(42)
        state = g.get_state()
        exact = _perm(g, 258).numpy().astype(np.float32)
        g.set_state(state)
        actual = jt.randperm(258, dtype='bfloat16', generator=g, algorithm='fisher_yates')
        np.testing.assert_array_equal(actual.float32().numpy(), round_bfloat16(exact))


@pytest.mark.parametrize('forward_mode,restored_mode', [('mt19937','native'),('native','mt19937')])
def test_rematerialization_keeps_forward_mode_after_global_mode_restore(forward_mode, restored_mode):
    from jittor.autograd.checkpoint import checkpoint
    with jt.flag_scope(use_cuda=0, auto_graph_replay=0, auto_flush_ops=0):
        jt.core.rng_manual_seed('cpu', 173, cpu_engine=forward_mode)
        before = jt.core.rng_state('cpu')
        expected = jt.random((19,)).numpy().copy()
        jt.core.set_rng_state('cpu', before)
        x = jt.ones((19,)).start_grad()
        result = checkpoint(lambda v: (v * jt.random((19,))).sum(), x,
                            use_reentrant=False, preserve_rng_state=True)
        np.testing.assert_allclose(result.numpy(), expected.sum(), rtol=1e-6, atol=1e-6)
        # Restore a genuinely different mode/position before backward. Replay
        # must use the original producer's snapshot without touching this one.
        jt.core.rng_manual_seed('cpu', 991, cpu_engine=restored_mode)
        jt.random((7,)).sync()
        outside = jt.core.rng_state('cpu')
        gradient = jt.grad(result, x)
        np.testing.assert_array_equal(gradient.numpy(), expected)
        assert jt.core.rng_state('cpu') == outside
        assert jt.core.rng_cpu_engine() == restored_mode
