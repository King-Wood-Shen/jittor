# macOS ARM64 native integer bindings and NumPy strides

- Status: scoped CPU build and targeted regressions passed; full structure gate failed
- Date: 2026-12-14
- Baseline: `c9f110a6e9b49687568ae68274e955a14ce1a5a3`, checked against remote PR #9 head before commit
- Owner: Jittor core maintainers
- Review when: Darwin integer aliases, NumPy C API, Python bindings or JIT key formatting change

Darwin `long` and the project's `int64` (`long long`) are distinct C++ types. The original
core build first failed in `py_converter.h`: NumPy requires `npy_intp*` strides, while
the temporary vector used `int64_t`; native `long` flag containers also lacked an explicit
Python conversion. Fixing those conflicts exposed ambiguous `unsigned long` overload
resolution in `JitKey << parameters.size()`.

Use NumPy's `npy_intp` for byte strides, add Apple-only `long` conversions through the
Python Long API, and forward Apple `long` / `unsigned long` key formatting to existing
`int64` / `uint64` formatters. Optimizer computation, reduction algorithms, GPU mathematics
and acceptance tolerances are unchanged.

Measured on Apple ARM64, Python 3.11.18, NumPy 1.26.4, Apple clang 21 and isolated libomp:

| Scope | Result |
|---|---|
| Cold core build | All 247 compilation units completed; CPU `.numpy()`, `.data` and transpose values correct |
| Existing storage-view regressions | 6 CPU parameters passed; 6 CUDA parameters skipped without a GPU |
| Existing `JIT_TEST(jit_key)` | Passed, including negative long, size_t and values beyond 32 bits |
| Public Torch shim | Namespace owned by Jittor, actual CPU tensor correct, fallback=0 |
| Original MS-Swift nodes | `test_custom_dataset` and `test_tool_message_join`: setup/call/teardown passed, zero skips and fallback=0 |
| Full structure gate | 1545 passed, 16 failed, 23 skipped; gate failed |
| Native CPU core | 91 passed, 7 failed, 44 skipped, 1 xfailed; all 7 failures are Apple clang rejecting extension `-fopenmp`; Torch core225passed/6failed/3skipped, all stopping at the same -fopenmp compilation error; combined316passed/13failed/47skipped/1xfailed, full core failed |

Both downstream cases use genuine installed Swift 4.5.2. All 532 installed file hashes
match pinned ff512877 before and after execution. Exact public dataset / processor
assets are reused, without model weights. The original 5749-row and ordered-column
assertions and both agent templates' complete decoded-string assertions are retained.
This certifies only those CPU cases, without CUDA, training, numerical-gradient or
performance claims.

Structure failures include missing `asv`, existing orphan documents and private paths,
macOS lacking `sched_getaffinity`, subprocess `-fopenmp` rejected by Apple clang,
error-category/environment-variable counts, and an independent syntax check omitting
`_XOPEN_SOURCE`. The complete unpatched baseline was not rerun, so all failures are
retained rather than represented as dynamically proven baseline failures. No checks
were weakened to hide them.

Targeted entries, using private CPU caches and explicit compiler/libomp configuration:

```bash
python -m pytest -q tests/core/test_storage_strides.py -k cpu
python -m pytest -q tests/codegen/test_jit_tests.py::TestJitTests::test_jit_key
JITTOR_TORCH_SHIM=1 python -m pytest -q tests/structure
```

Raw logs, the complete patch and official-case evidence remain outside the repository,
identified by the actual baseline plus patch SHA. This report does not claim execution
of the new targeted tests on Linux or other backends.
