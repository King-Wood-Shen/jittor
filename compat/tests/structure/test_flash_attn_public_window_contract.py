"""Framework-free public FlashAttention boundary contracts, not device evidence.

Compile the actual facade definitions with opaque native/fallback sentinels.
No Jittor/Torch initialization or kernel execution is needed for API checks.
Mask checks use fixed expected key sets rather than the implementation formula.
"""
import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np


SOURCE = (Path(__file__).resolve().parents[2]
          / "shim/resources/stubs/flash_attn/__init__.py")
ENTRIES = ["flash_attn_func", "flash_attn_qkvpacked_func",
           "flash_attn_kvpacked_func", "flash_attn_varlen_func",
           "flash_attn_varlen_qkvpacked_func", "flash_attn_varlen_kvpacked_func"]


def facade():
    tree = ast.parse(SOURCE.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in ENTRIES + ["_flash_attention_mask"]]
    namespace = {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


class Packed:
    """Opaque slicing token: materialization must never be needed for forwarding."""
    def __getitem__(self, key):
        return ("slice", key)


class FlashPublicWindowContract(unittest.TestCase):
    def test_all_six_explicit_signatures(self):
        namespace = facade()
        for name in ENTRIES:
            with self.subTest(entry=name):
                signature = inspect.signature(namespace[name])
                self.assertEqual(signature.parameters["window_size"].default, (-1, -1))
                keys = list(signature.parameters)
                self.assertEqual(keys.index("window_size"), keys.index("causal") + 1)

    def test_native_positional_tail_and_keyword_forwarding(self):
        for name in ENTRIES:
            namespace = facade()
            function = namespace[name]
            slots = list(inspect.signature(function).parameters)
            prefix = [object() for _ in range(slots.index("causal"))]
            result, tail = object(), object()
            seen = []
            namespace["_call_native"] = lambda *args, **kwargs: (seen.append((args, kwargs)), result)[1]
            with self.subTest(entry=name, mode="positional"):
                self.assertIs(function(*prefix, True, (2, 1), tail, deterministic=True), result)
                self.assertEqual(seen, [((name, *prefix, True, (2, 1), tail), {"deterministic": True})])
            seen.clear()
            with self.subTest(entry=name, mode="keyword"):
                self.assertIs(function(*prefix, causal=True, window_size=(5, 0)), result)
                self.assertEqual(seen, [((name, *prefix, True, (5, 0)), {})])

    def test_math_fallback_receives_window_for_all_layouts(self):
        for name in ENTRIES:
            namespace = facade()
            function = namespace[name]
            slots = list(inspect.signature(function).parameters)
            prefix = [Packed() for _ in range(slots.index("dropout_p"))]
            seen = []
            result = object()
            namespace["_call_native"] = lambda *args, **kwargs: None
            def fallback(*args):
                seen.append(args)
                return result
            namespace["_dense_core"] = fallback
            namespace["_varlen_core"] = fallback
            with self.subTest(entry=name):
                self.assertIs(function(*prefix, dropout_p=.125, softmax_scale=.375,
                                       causal=True, window_size=(3, 1)), result)
                self.assertEqual(len(seen), 1)
                self.assertEqual(seen[0][-4:], (True, .375, .125, (3, 1)))

    def test_fixed_keep_masks_empty_rows_and_asymmetric_windows(self):
        namespace = facade()
        devices = []
        def arange(n, device):
            devices.append(device)
            return np.arange(n)
        def ones(shape, dtype, device):
            devices.append(device)
            return np.ones(shape, dtype=dtype)
        namespace["torch"] = SimpleNamespace(arange=arange, ones=ones, bool=np.bool_)
        # Each list names the allowed key indices for each query row.
        cases = [(1, 3, True, (-1, -1), [[0, 1, 2]]),
                 (2, 4, True, (-1, -1), [[0, 1, 2], [0, 1, 2, 3]]),
                 (3, 2, True, (-1, -1), [[], [0], [0, 1]]),
                 (2, 4, False, (1, 0), [[1, 2], [2, 3]]),
                 (2, 4, True, (1, 3), [[1, 2], [2, 3]]),
                 (3, 2, False, (0, 0), [[], [0], [1]]),
                 (2, 4, False, (-1, 0), [[0, 1, 2], [0, 1, 2, 3]]),
                 (2, 4, False, (0, -1), [[2, 3], [3]])]
        marker = object()
        for nq, nk, causal, window, expected in cases:
            with self.subTest(shape=(nq, nk), causal=causal, window=window):
                keep, is_causal = namespace["_flash_attention_mask"](nq, nk, causal, window, marker)
                self.assertFalse(is_causal)
                self.assertEqual([np.flatnonzero(row).tolist() for row in keep], expected)
        self.assertTrue(devices)
        self.assertTrue(all(device is marker for device in devices))

    def test_no_mask_shortcuts_preserve_standard_sdpa(self):
        namespace = facade()
        # With these shortcuts no Torch operation is allowed or needed.
        self.assertEqual(namespace["_flash_attention_mask"](2, 2, True, (-1, -1), object()), (None, True))
        self.assertEqual(namespace["_flash_attention_mask"](1, 3, False, (-1, -1), object()), (None, False))


if __name__ == "__main__":
    unittest.main()
