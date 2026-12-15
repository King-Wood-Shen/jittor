# CUDA division by a Python scalar: reciprocal rounding and constant gradients

- Status: bounded CUDA component validation passed; release CPU core/smoke and final structure gates are recorded separately.
- Date: 2026-12-16
- Base: `e4217614af297cb75700ba333d64e9bed0d8eaad`; validated code tree: `01747f03583e6fb480873bdde267a58879c3de4c`.
- Owner: Jittor core maintainers
- Review when: Torch scalar division, dtype promotion, device dispatch or constant-autograd policy changes.

## Cause and repair contract

The real Torch 2.13.0+cu130 CUDA path for a Python scalar divisor computes a high-precision reciprocal, casts it to the opmath dtype, then multiplies. Direct division can differ at FP32/FP64 rounding boundaries; the original Phi3Su RoPE frequency calculation exposed this difference. The earlier [Python float division report](2026-11-01-python-float-division.en.md) used a different Torch version and does not replace the actual 2.13 bit patterns recorded here.

The repair belongs to `jittor.compat.torch`: Python `value / scalar`, `torch.div` and the Python fallback share one selector. Only floating-point CUDA Tensors divided by a finite, nonzero Python int/float use the new path. FP16/BF16 use FP32 opmath, FP64 keeps FP64, and the result returns to its original dtype. The reciprocal is a stopped-gradient constant; numerator gradients retain leaf precision, and non-differentiable inputs do not acquire a differentiable constant path.

Tensor divisors, including 0-D Tensors, reflected division, rounding_mode, bool/complex/NumPy scalars, non-finite values, zero and integers outside int64 keep their existing dispatch. CPU and NPU do not select this CUDA helper. Source-branch review does not establish numerical device validation for those backends or CUDA 0-D divisors. This change does not rewrite native `jt.Var` default computation semantics.

## Actual validation

One RTX 4090, numeric Step `268138.0`: normal CUDA bootstrap completed, the actual core SHA is preserved in that run's evidence, cuBLAS was loaded, and backend fallback was0. Both public tests in `compat/tests/torch/test_cuda_python_scalar_division.py` executed: **2 passed, 0 skipped**.

- Six fixed FP32/FP64 numerators, Python int/float96 and3 and pi, through operator division, torch.div and the Python fallback, matched real Native bit patterns exactly.
- FP32/FP64/FP16/BF16 constant-gradient stopping, output/leaf-gradient dtype and device, and analytic `1/scalar` gradients matched bitwise.

The same public repair also ran the original Phi3Su class with `[1,32,1320,96]` input and `[1,1320]` positions. Three repetitions of inv_freq/cos/sin matched Native `267348.0` arrays bitwise with `private_arithmetic_patch=false`. This is additional component evidence. CUDA 0-D Tensor-divisor dispatch was source-reviewed only, without a new device execution claim.

The same three source files already passed **31 CPU promotion/constant-gradient checks** and the full structure gate (**1588 passed,6 skipped**); these results are reused within their applicable scope. CPU does not execute the two new CUDA numerical tests. The release tree still requires normal core/smoke and structure checks for added documentation/manifests; their terminal results belong in the PR validation record. Where cmake is absent, stock optional-oneDNN-unavailable behavior is retained, without downloading dependencies or disabling libraries to obtain a pass.

## Reproduction and limits

Use an isolated state/cache and complete normal bootstrap on a real CUDA device before running:

```bash
JITTOR_TORCH_SHIM=1 JITTOR_TEST_DEVICES=cuda PYTHONPATH=python \
  python -m pytest -q compat/tests/torch/test_cuda_python_scalar_division.py
python tools/run_test_suite.py --tier core --backend cpu
python tools/run_test_suite.py --tier smoke --backend cpu
```

The original full-model default request remains unvalidated: this run stopped at a private layer-metadata gate before its first forward, which is neither a model-mathematics failure nor a pass. The official original node, full-model L2, this helper's CPU/NPU numerical coverage and performance L4 are outside this report's passed scope. Raw JUnit, Native gold, core identity, physical-device records and arrays are unversioned `$JITTOR_LAB_ROOT` evidence; the PR records their provenance and SHA values rather than storing logs or binaries in the repository.
