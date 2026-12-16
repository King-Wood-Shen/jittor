"""Dropout install and source ownership without framework compilation."""
import ast
from pathlib import Path
import struct
import types
import unittest

ROOT = Path(__file__).resolve().parents[3]


def load_definitions():
    path = ROOT / "compat/torch/installers/nn/dropout.py"
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    scope = {"struct": struct}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


class TestDropoutOwner(unittest.TestCase):
    def test_module_routes_only_its_original_training_arguments(self):
        scope = load_definitions()
        calls = []
        scope["dropout"] = lambda value, **kw: calls.append((value, kw))
        layer = types.SimpleNamespace(p=.05, is_train=True, inplace=False)
        value = object()
        scope["module_execute"](layer, value)
        self.assertEqual(calls, [(value, {"p": .05, "training": True, "inplace": False})])

    def test_physical_dtype_uses_native_descriptor(self):
        scope = load_definitions()
        class Descriptor:
            def __get__(self, instance, owner):
                return "float32"
        class Tensor:
            _frontend_native_dtype = Descriptor()
        # Keep descriptor behavior as a descriptor, not a property read result.
        class Physical(type):
            def __getattribute__(cls, name):
                if name == "_frontend_native_dtype":
                    return Descriptor()
                return super().__getattribute__(name)
        class Value(metaclass=Physical):
            pass
        scope["dtype_name"] = lambda x: x
        self.assertEqual(scope["_physical_dtype"](Value()), "float32")

    def test_float32_keep_scale_has_native_rounding(self):
        f32 = load_definitions()["_float32"]
        self.assertEqual(struct.pack("=f", f32(1.0/f32(.95))), bytes.fromhex("a2bc863f"))

    def test_mask_op_saves_uint64_span_only_when_preserved(self):
        root = ROOT / "backends/cuda/kernels/curand"
        header = (root / "curand_dropout_keep_op.h").read_text()
        source = (root / "curand_dropout_keep_op.cc").read_text()
        self.assertIn("uint64 seed = 0", header)
        self.assertIn("uint64 offset = 0", header)
        self.assertIn("preserve_rng(rematerialization_preserves_rng())", source)
        self.assertIn("if (executed && !preserve_rng)", source)
        constructor = source.split("#else", 1)[0]
        self.assertIn("curand_reserve_philox(increment)", constructor)
        self.assertIn("accepts_storage_strides = true", header)
        self.assertIn("curand_reserve_philox(increment)", source)
        self.assertIn("if (n == 0) return", source)
        self.assertNotIn("curandCreateGenerator", source)
        self.assertNotIn("curandSetPseudoRandomGeneratorSeed", source)
        self.assertNotIn("sync_all", source)

    def test_install_patches_target_class_and_functional_only(self):
        extra = (ROOT / "compat/torch/installers/nn/extras.py").read_text()
        functional = (ROOT / "compat/torch/installers/nn/functional.py").read_text()
        native = (ROOT / "python/jittor/nn/modules/dropout.py").read_text()
        self.assertIn("nn.Dropout.execute = _dropout_execute", extra)
        self.assertIn("F.dropout = _torch_dropout", functional)
        self.assertNotIn("curand_dropout_keep", native)
        self.assertNotIn("_torch_dropout", native)


if __name__ == "__main__":
    unittest.main()
