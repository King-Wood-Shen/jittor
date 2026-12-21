"""FlashAttention build policy must separate the two numerical contracts."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from jittor.compat.shim.backends import flash_attention as fa


class FlashBuildMathTest(unittest.TestCase):
    # Keep the source revision constant even when the test is staged outside Git.
    @patch.object(fa.subprocess, "check_output", return_value="a" * 40)
    def test_flags_and_cache_identity(self, revision):
        key = "JITTOR_FLASH_ATTN_BUILD_MATH"
        root = Path(__file__).resolve().parent
        with patch.dict(os.environ), patch.object(fa, "_official_head_dims", return_value=["128"]), \
                patch.object(fa, "_official_dtypes", return_value=["bf16"]), \
                patch.object(fa, "_default_build_root", side_effect=lambda *parts: parts[-1]):
            def identity():
                return (fa._backend_environment_key(), fa._official_build_dir(root),
                        fa._official_packed_build_dir(root))

            os.environ.pop(key, None)
            default = fa._official_flags()
            self.assertIn("-DUNFUSE_FMA", default[0])
            self.assertIn("-DUNFUSE_FMA", default[1])
            self.assertIn("--prec-div=true", default[1])
            self.assertNotIn("--use_fast_math", default[1])
            os.environ[key] = "torch"
            self.assertEqual(default, fa._official_flags())
            reference = identity()
            os.environ[key] = "external"
            host, cuda = fa._official_flags()
            self.assertNotIn("-DUNFUSE_FMA", host + cuda)
            self.assertNotIn("--prec-div=true", cuda)
            self.assertIn("--use_fast_math", cuda)
            for before, after in zip(reference, identity()):
                self.assertNotEqual(before, after)
            os.environ[key] = "torch"
            self.assertEqual(reference, identity())
            os.environ[key] = "invalid"
            with self.assertRaisesRegex(ValueError, key):
                fa._official_flags()
