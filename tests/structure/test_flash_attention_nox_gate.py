"""A required FlashAttention session keeps a genuine, isolated CUDA oracle."""

from pathlib import Path
import os

import pytest

from _helpers.nox_probe import _FakeSession, _load_noxfile


def configure(monkeypatch, tmp_path):
    paths = {}
    for name in ("JITTOR_FLASH_ATTN_JITTOR_SRC", "JITTOR_FLASH_ATTN_ORACLE_CUDA_HOME"):
        path = tmp_path / name.lower()
        path.mkdir()
        paths[name] = str(path)
    extension = tmp_path / "flash_attn_2_cuda.so"
    extension.write_bytes(b"session configuration fixture; never imported")
    paths["JITTOR_FLASH_ATTN_ORACLE_EXTENSION"] = str(extension)
    proof = tmp_path / 'source-proof.json'
    proof.write_text('{}')
    paths['JITTOR_FLASH_ATTN_SOURCE_PROOF'] = str(proof)
    paths.update(REAL_TORCH_PYTHON="/opt/oracle/bin/python", JITTOR_CI_PYTHON="/opt/native/bin/python",
                 JITTOR_TEST_DEVICES="cuda", CUDA_VISIBLE_DEVICES="2", JT_BUILD_NVCC_PATH="/opt/cuda/bin/nvcc",
                 JITTOR_SOURCE_ROOT="/foreign/source", OMP_NUM_THREADS="3")
    for name, value in paths.items():
        monkeypatch.setenv(name, value)
    return paths


def test_flash_session_requires_execution_and_isolates_oracle(monkeypatch, tmp_path):
    paths = configure(monkeypatch, tmp_path)
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/opt/native/bin/python3-config")
    session.python = False
    run = session.run

    def check_oracle_state_before_workers(*args, **kwargs):
        if 'pytest' in args:
            assert Path(kwargs['env']['JITTOR_FLASH_ATTN_ORACLE_STATE']).is_dir()
        return run(*args, **kwargs)

    monkeypatch.setattr(session, 'run', check_oracle_state_before_workers)
    module["ecosystem_flash_attention"](session)
    oracle = [kw["env"] for args, kw in session.calls if args[0] == "/opt/oracle/bin/python"]
    assert len(oracle) == 1
    assert not oracle[0]["PYTHONPATH"] and not oracle[0]["LD_LIBRARY_PATH"]
    assert not oracle[0]["JITTOR_SOURCE_ROOT"] and oracle[0]["JITTOR_TORCH_SHIM"] == "0"
    assert oracle[0]["CUDA_HOME"] == paths["JITTOR_FLASH_ATTN_ORACLE_CUDA_HOME"]
    executions = [(args, kw["env"]) for args, kw in session.calls if "pytest" in args]
    assert len(executions) == 1
    args, env = executions[0]
    assert "compat/tests/torch/test_ecosystem_flash_attention.py" in args
    assert env["JITTOR_REQUIRE_FLASH_ATTENTION"] == env["JITTOR_REQUIRE_REAL_TORCH"] == "1"
    assert env["JITTOR_FLASH_ATTN_JITTOR_REQUIRED"] == env["JITTOR_TEST_REQUIRE_EXECUTION"] == "1"
    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert {env[name] for name in module["THREAD_POOL_ENV_NAMES"]} == {"3"}
    assert env["JITTOR_HOME"].endswith("ecosystem-flash-attention/jittor-home")
    assert Path(env['TMPDIR']) not in Path(env['JITTOR_TORCH_CACHE_ROOT']).parents
    assert env['JITTOR_FLASH_ATTN_SOURCE_PROOF'] == paths['JITTOR_FLASH_ATTN_SOURCE_PROOF']
    collectors = [(args, kw) for args, kw in session.calls if any('collect_scorecard.py' in str(a) for a in args)]
    assert len(collectors) == 1
    assert '--source-proof' in collectors[0][0] and '--baseline' in collectors[0][0]
    assert Path(env['TMPDIR']) not in Path(env['JITTOR_FLASH_ATTN_ORACLE_STATE']).parents
    deployments = [args for args, _ in session.calls if 'jittor.compat.shim.deploy' in args]
    assert len(deployments) == 2 and '--target' in deployments[0] and '--check' in deployments[1]
    target = deployments[0][deployments[0].index('--target') + 1]
    assert target in env['PYTHONPATH'].split(os.pathsep)
    assert target not in oracle[0]['PYTHONPATH']


@pytest.mark.parametrize("missing", ("upstream", "extension", "cuda_home", "oracle", "cpu", "allocation", "nvcc", "source_proof"))
def test_flash_session_rejects_missing_configuration_before_interpreter(monkeypatch, tmp_path, missing):
    configure(monkeypatch, tmp_path)
    names = {"upstream": "JITTOR_FLASH_ATTN_JITTOR_SRC", "extension": "JITTOR_FLASH_ATTN_ORACLE_EXTENSION",
             "cuda_home": "JITTOR_FLASH_ATTN_ORACLE_CUDA_HOME", "oracle": "REAL_TORCH_PYTHON",
             "allocation": "CUDA_VISIBLE_DEVICES", 'source_proof': 'JITTOR_FLASH_ATTN_SOURCE_PROOF'}
    if missing in names:
        monkeypatch.delenv(names[missing])
    elif missing == "cpu":
        monkeypatch.setenv("JITTOR_TEST_DEVICES", "cpu")
    else:
        monkeypatch.delenv("JT_BUILD_NVCC_PATH")
        monkeypatch.delenv("nvcc_path", raising=False)
        monkeypatch.setenv("PATH", "")
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/opt/native/bin/python3-config")
    session.python = False
    with pytest.raises(AssertionError, match="FlashAttention"):
        module["ecosystem_flash_attention"](session)
    assert not session.calls


_FLASH_BUILD_SOURCE = (Path(__file__).resolve().parents[2]
                       / "python/jittor/compat/shim/backends/flash_attention/official_build.py")

def _flash_build_contract_namespace(monkeypatch, tmp_path):
    """Exercise real build functions without importing the device runtime."""
    import ast
    import hashlib
    import pathlib
    import sys
    import types

    source = _FLASH_BUILD_SOURCE
    tree = ast.parse(source.read_text())
    selected = {"_official_flags", "_official_build_dir", "_official_packed_build_dir",
                "_official_import_identity"}
    module = ast.parse("")
    module.body = [node for node in tree.body
                   if (isinstance(node, ast.ImportFrom) and node.module == "__future__")
                   or (isinstance(node, ast.FunctionDef) and node.name in selected)]
    name = "_flash_build_precision_contract_facade"
    facade = types.ModuleType(name)
    namespace = {"__package__": name, "pathlib": pathlib}
    exec(compile(module, str(source), "exec"), namespace)
    facade.os = os
    facade.pathlib = pathlib
    facade.hashlib = hashlib
    facade.subprocess = types.SimpleNamespace(
        check_output=lambda *args, **kwargs: "fixed-source-head\n", DEVNULL=-3)
    facade.EXPECTED = (OSError,)
    facade.swallowed = lambda *args: None
    facade._official_head_dims = lambda root: ["64"]
    facade._official_dtypes = lambda: ["bf16"]
    facade._official_flags = namespace["_official_flags"]
    facade._default_build_root = lambda *parts: str(tmp_path.joinpath("cache", *parts))
    facade._BACKEND_LOAD_GENERATION = 0
    monkeypatch.setitem(sys.modules, name, facade)
    return namespace, facade


def test_official_flash_uses_native_score_and_normalization_rounding(monkeypatch, tmp_path):
    functions, _ = _flash_build_contract_namespace(monkeypatch, tmp_path)
    _, cuda = functions["_official_flags"]()
    assert "-DUNFUSE_FMA" in cuda
    assert "--prec-div=true" in cuda
    assert cuda.index("--prec-div=true") > cuda.index("--use_fast_math")


def test_official_flash_math_policy_separates_both_binary_and_import_identities(monkeypatch, tmp_path):
    functions, facade = _flash_build_contract_namespace(monkeypatch, tmp_path)
    root = tmp_path / "upstream"
    root.mkdir()
    common, cuda = functions["_official_flags"]()
    first = [functions[key](root) for key in ("_official_build_dir", "_official_packed_build_dir")]
    assert first == [functions[key](root) for key in ("_official_build_dir", "_official_packed_build_dir")]
    facade._official_flags = lambda: (common, cuda + ["--prec-div=false"])
    changed = [functions[key](root) for key in ("_official_build_dir", "_official_packed_build_dir")]
    assert all(a != b for a, b in zip(first, changed))
    for index, module_name in enumerate(("flash_attn_2_cuda_jittor", "flash_attn_2_cuda_jittor_packed")):
        before = functions["_official_import_identity"]("contract", first[index], module_name)
        after = functions["_official_import_identity"]("contract", changed[index], module_name)
        assert before != after
        assert before.rsplit(".", 1)[-1] == after.rsplit(".", 1)[-1] == module_name
