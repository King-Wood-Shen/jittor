"""Check isolation of the standalone FlashAttention compiler policy."""
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from jittor.compat.shim.backends import flash_attention as fa


class TestFlashCompileFlags(unittest.TestCase):
    def test_upstream_math_is_opt_in(self):
        key = "JITTOR_FLASH_ATTN_UPSTREAM_MATH"
        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            source = os.environ.get("JITTOR_FLASH_ATTN_JITTOR_SRC")
            root = Path(source or tmp)
            if not source:
                subprocess.run(["git", "init", "-q", tmp], check=True)
                subprocess.run(["git", "-C", tmp, "-c", "user.name=Fixture",
                                "-c", "user.email=fixture@example.invalid",
                                "commit", "--allow-empty", "-qm", "fixture"], check=True)
            os.environ.pop(key, None)
            default = fa._official_flags()
            dirs = (fa._official_build_dir, fa._official_packed_build_dir)
            initial = [build(root) for build in dirs]
            self.assertIn("--prec-div=true", default[1])
            self.assertNotIn("--use_fast_math", default[1])
            for flags in default:
                self.assertIn("-DUNFUSE_FMA", flags)
            os.environ[key] = "1"
            host, cuda = fa._official_flags()
            self.assertNotIn("-DUNFUSE_FMA", host + cuda)
            self.assertNotIn("--prec-div=true", cuda)
            self.assertIn("--use_fast_math", cuda)
            for old, build in zip(initial, dirs):
                self.assertNotEqual(old, build(root))
            os.environ[key] = "0"
            self.assertEqual(default, fa._official_flags())
            self.assertEqual(initial, [build(root) for build in dirs])
