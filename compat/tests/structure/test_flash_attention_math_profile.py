"""Execute build/selection contracts without importing Torch or native Jittor."""
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import types
import typing
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "compat/shim/backends/flash_attention/official_build.py"
LOADER = ROOT / "compat/shim/backends/flash_attention/__init__.py"
NAME = "_flash_math_profile_contract"


def functions(path, names, namespace):
    source = ast.parse(path.read_text())
    nodes = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


class TestFlashMathProfile(unittest.TestCase):
    def setUp(self):
        self.environment = mock.patch.dict(os.environ, {}, clear=False)
        self.environment.start()
        os.environ.pop("JITTOR_FLASH_ATTN_MATH_PROFILE", None)
        self.module = types.ModuleType(NAME)
        self.modules = mock.patch.dict(sys.modules, {NAME: self.module})
        self.modules.start()
        self.addCleanup(self.environment.stop)
        self.addCleanup(self.modules.stop)
        m = self.module
        m.__package__ = NAME
        m.os, m.pathlib, m.hashlib = os, __import__("pathlib"), hashlib
        m.subprocess = types.SimpleNamespace(check_output=lambda *a, **k: "fixed-head", DEVNULL=-3)
        m.Optional, m.Tuple, m.List, m.ModuleType = typing.Optional, typing.Tuple, typing.List, types.ModuleType
        m._ACTIVE_OFFICIAL_MATH_CONFIG = None
        m._OFFICIAL_MATH_BUILD_MARKER = object()
        m._BACKEND_LOAD_GENERATION = 0
        m.EXPECTED = (OSError, ValueError)
        m.swallowed = mock.Mock()
        m._official_head_dims = lambda root: ["128"]
        m._official_dtypes = lambda: ["fp16", "bf16"]
        m._default_build_root = lambda *parts: "/".join(parts)
        functions(BUILD, {"_official_math_config", "_official_math_identity", "_official_flags",
                         "_validate_official_math_backend", "_official_build_dir",
                         "_official_packed_build_dir", "_official_import_identity"}, m.__dict__)

    def profile(self, name):
        os.environ["JITTOR_FLASH_ATTN_MATH_PROFILE"] = name
        return self.module._official_math_config()

    def loader(self):
        m = self.module
        m._UNSET = object()
        m._BACKEND, m._BACKEND_NAME = m._UNSET, "math"
        m._BACKEND_CONFIG_KEY = m._BACKEND_PUBLICATION_TOKEN = None
        m._BACKEND_MODULE_INCARNATION = 1
        m._LAST_ERROR, m._LOADING = None, False
        self.epoch = 0
        m.enabled = lambda: True
        m._backend_environment_key = lambda: (("JITTOR_FLASH_ATTN_MATH_PROFILE", os.environ.get("JITTOR_FLASH_ATTN_MATH_PROFILE")),)
        m._stable_backend_environment_key = lambda: (m._backend_environment_key(), self.epoch)
        m._backend_config_key = lambda: (m._backend_environment_key(), ())
        m.backend_environment_epoch = lambda: self.epoch
        m.explicit_source_roots = lambda: ["/source"]
        m.candidate_source_roots = lambda: []
        m._import_from_known_modules = lambda: None
        self.loaded = []
        def build(root):
            backend = types.ModuleType("controlled")
            backend._flashattn_jittor_official = True
            backend._flashattn_jittor_math_builder = m._OFFICIAL_MATH_BUILD_MARKER
            backend._flashattn_jittor_math_config = m._official_math_config()
            self.loaded.append(backend)
            return backend
        m._load_from_source_root = build
        functions(LOADER, {"_load_backend_locked", "backend_math_profile"}, m.__dict__)
        return m._load_backend_locked

    def test_default_official_flags_unchanged_and_opt_in_exact_delta(self):
        m = self.module
        default = m._official_math_config()
        self.assertEqual(default, self.profile("official"))
        common, cuda = m._official_flags()
        self.assertIn("--use_fast_math", cuda)
        self.assertNotIn("-DUNFUSE_FMA", common + cuda)
        precise = self.profile("torch_sdpa")
        self.assertEqual(precise[1], tuple(common + ["-DUNFUSE_FMA"]))
        self.assertEqual(precise[2], tuple([x for x in cuda if x != "--use_fast_math"] + ["-DUNFUSE_FMA"]))
        self.assertNotIn("--fmad=false", precise[2])
        mutable = m._official_flags()[1]
        mutable.append("not-a-real-flag")
        self.assertNotIn("not-a-real-flag", m._official_math_config()[2])

    def test_unknown_profile_rejected_before_cached_backend_or_discovery(self):
        load = self.loader()
        load()
        self.module._load_from_source_root = mock.Mock()
        os.environ["JITTOR_FLASH_ATTN_MATH_PROFILE"] = "typo"
        with self.assertRaisesRegex(ValueError, "official or torch_sdpa"):
            load()
        self.module._load_from_source_root.assert_not_called()

    def test_both_digests_and_imports_include_profile_and_actual_flags(self):
        m = self.module
        root = Path("/source")
        official = (m._official_build_dir(root), m._official_packed_build_dir(root))
        config = self.profile("torch_sdpa")
        precise = (m._official_build_dir(root), m._official_packed_build_dir(root))
        self.assertNotEqual(official[0], precise[0])
        self.assertNotEqual(official[1], precise[1])
        self.assertEqual(precise, (m._official_build_dir(root), m._official_packed_build_dir(root)))
        self.assertNotEqual(m._official_import_identity("low", official[0], "extension"),
                            m._official_import_identity("low", precise[0], "extension"))
        m._ACTIVE_OFFICIAL_MATH_CONFIG = (config[0], config[1], config[2] + ("-lineinfo",))
        self.assertNotEqual(precise[0], m._official_build_dir(root))
        self.assertNotEqual(precise[1], m._official_packed_build_dir(root))

    def test_profile_switch_reloads_preserving_old_callable_reference(self):
        load = self.loader()
        first = load()
        first.call = lambda: first._flashattn_jittor_math_config
        old_call = first.call
        self.assertIs(load(), first)
        self.profile("torch_sdpa"); self.epoch += 1
        second = load()
        self.assertIsNot(first, second)
        self.assertEqual(second._flashattn_jittor_math_config[0], "torch_sdpa")
        self.assertEqual(old_call()[0], "official")
        self.profile("official"); self.epoch += 1
        third = load()
        self.assertIsNot(third, second)
        self.assertEqual(self.module._BACKEND_LOAD_GENERATION, 3)
        self.assertEqual(self.module._BACKEND_PUBLICATION_TOKEN, (1, 3, 2))
        self.assertIsNone(self.module._ACTIVE_OFFICIAL_MATH_CONFIG)

    def test_negative_cache_invalidates_on_profile_switch(self):
        load = self.loader()
        self.module._load_from_source_root = mock.Mock(return_value=None)
        self.assertIsNone(load()); self.assertIsNone(load())
        self.assertEqual(self.module._load_from_source_root.call_count, 1)
        self.profile("torch_sdpa"); self.epoch += 1
        self.assertIsNone(load())
        self.assertEqual(self.module._load_from_source_root.call_count, 2)

    def test_installed_or_custom_backend_cannot_claim_opt_in(self):
        for installed in (True, False):
            with self.subTest(installed=installed):
                load = self.loader()
                custom = types.ModuleType("uncontrolled")
                self.module.explicit_source_roots = lambda: [] if installed else ["/manifest-source"]
                self.module._import_from_known_modules = lambda: custom
                self.module._load_from_source_root = lambda root: custom
                self.assertIs(load(), custom)  # Preserve the default discovery contract.
                self.profile("torch_sdpa"); self.epoch += 1
                with self.assertRaisesRegex(RuntimeError, "controlled official source builder"):
                    load()
                self.assertIsNone(self.module._ACTIVE_OFFICIAL_MATH_CONFIG)
                self.profile("official")

    def test_build_environment_race_freezes_flags_and_does_not_publish(self):
        load = self.loader()
        self.profile("torch_sdpa")
        m = self.module
        captured = []
        def racing_build(root):
            first = m._official_math_config()
            os.environ["JITTOR_FLASH_ATTN_MATH_PROFILE"] = "official"
            self.epoch += 1
            captured.extend((first, m._official_math_config(), tuple(map(tuple, m._official_flags()))))
            result = types.ModuleType("controlled")
            result._flashattn_jittor_official = True
            result._flashattn_jittor_math_builder = m._OFFICIAL_MATH_BUILD_MARKER
            result._flashattn_jittor_math_config = first
            return result
        m._load_from_source_root = racing_build
        result = load()
        self.assertEqual(captured[0], captured[1])
        self.assertEqual(captured[2], captured[0][1:])
        self.assertEqual(result._flashattn_jittor_math_config[0], "torch_sdpa")
        self.assertIsNone(m._BACKEND_CONFIG_KEY)
        self.assertIsNone(m._BACKEND_PUBLICATION_TOKEN)
        self.assertIsNone(m._ACTIVE_OFFICIAL_MATH_CONFIG)
        self.assertEqual(m._official_math_config()[0], "official")

    def test_real_builder_passes_frozen_flags_to_both_extension_loads(self):
        m = self.module
        config = self.profile("torch_sdpa")
        m._ACTIVE_OFFICIAL_MATH_CONFIG = config
        m._looks_like_official_flash_attention = lambda root: True
        m._ensure_official_cutlass = lambda root: True
        m._official_sources = lambda root: ["/source/kernel.cu"]
        m._official_stub_source = lambda build, root: "/source/stub.cu"
        m._official_packed_source = lambda build: "/source/packed.cu"
        m._direct_packed_enabled = lambda: True
        m._verbose = lambda: False
        m._truthy = lambda value: False
        m._log = mock.Mock()
        m._make_official_backend = lambda low, root, packed: types.ModuleType("controlled")
        m._remember_error = mock.Mock()
        functions(BUILD, {"_load_official_flash_attention", "_load_official_packed_flash_attention"}, m.__dict__)
        calls = []
        def extension_load(**kwargs):
            calls.append(kwargs)
            os.environ["JITTOR_FLASH_ATTN_MATH_PROFILE"] = "official"
            binary = types.ModuleType(kwargs["name"])
            binary.__file__ = kwargs["build_directory"] + "/" + kwargs["name"] + ".so"
            return binary
        # Provide only this import target as an inert build seam; no real
        # jittor/torch package is imported and no compiler or CUDA is invoked.
        seam_name = "jittor.compat.shim.cpp_extension.torch_utils"
        seam = types.ModuleType(seam_name)
        seam.load = extension_load
        with mock.patch.dict(sys.modules, {seam_name: seam}):
            backend = m._load_official_flash_attention(Path("/source"))
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertEqual(tuple(call["extra_cflags"]), config[1])
            self.assertEqual(tuple(call["extra_cuda_cflags"]), config[2])
            self.assertIn("-DUNFUSE_FMA", call["extra_cuda_cflags"])
            self.assertNotIn("--use_fast_math", call["extra_cuda_cflags"])
        self.assertEqual(calls[1]["extra_ldflags"][0],
                         os.path.abspath(calls[0]["build_directory"] + "/" + calls[0]["name"] + ".so"))
        self.assertEqual(backend._flashattn_jittor_math_config, config)

    def test_metadata_query_is_read_only_and_does_not_load(self):
        load = self.loader()
        m = self.module
        self.assertIsNone(m.backend_math_profile())
        self.assertEqual(len(self.loaded), 0)
        first = load()
        report = m.backend_math_profile()
        self.assertEqual(report["profile"], "official")
        report["cuda_cflags"].append("tamper-with-returned-copy")
        self.assertNotIn("tamper-with-returned-copy", m.backend_math_profile()["cuda_cflags"])
        self.profile("torch_sdpa"); self.epoch += 1
        # Reading metadata does not compile the newly requested profile.
        self.assertEqual(m.backend_math_profile()["profile"], "official")
        self.assertEqual(len(self.loaded), 1)
        load()
        self.assertEqual(m.backend_math_profile()["profile"], "torch_sdpa")
        self.assertEqual(m.backend_math_profile(first)["profile"], "official")
        self.assertFalse(m.backend_math_profile()["core_strict_contract"])
        self.assertIsNone(m.backend_math_profile(types.ModuleType("custom")))

    def test_custom_module_self_description_is_not_controlled_build_identity(self):
        self.loader()
        config = self.profile("torch_sdpa")
        custom = types.ModuleType("custom")
        custom._flashattn_jittor_official = True
        custom._flashattn_jittor_math_config = config
        with self.assertRaisesRegex(RuntimeError, "controlled official source builder"):
            self.module._validate_official_math_backend(custom, config)
        self.assertIsNone(self.module.backend_math_profile(custom))

    def test_profile_registered_with_external_backend_environment(self):
        tree = ast.parse(LOADER.read_text())
        specs = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "ExternalBackendSpec"]
        self.assertEqual(len(specs), 1)
        env = next(k.value for k in specs[0].keywords if k.arg == "environment_names")
        self.assertIn("JITTOR_FLASH_ATTN_MATH_PROFILE", ast.literal_eval(env))


if __name__ == "__main__":
    unittest.main()
