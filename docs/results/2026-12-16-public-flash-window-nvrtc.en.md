# Public Flash windows and NVRTC loading for the cuDNN helper

- Status: bounded component CUDA verification passed; release CPU and package qualification are recorded separately in the PR.
- Date: 2026-12-16
- Base: `ec41093a8083877fb030bdaba026d7b600cd7263`; reused component source trees `88fbe72c80900ab1099965f67e018cafae811388` and `56ccac15cb9a32099e079fa5abe927c60a7d8982`.
- Owner: Jittor core maintainers
- Review when: public Flash arguments, SDPA mask semantics, CUDA wheel library discovery or cuDNN frontend helper loading changes.

## Cause and contract

The public Flash facade's generic SDPA path previously reused standard SDPA causal semantics, missing FA2 >=2.1 bottom-right alignment and window arguments. The facade now aligns each query to `row + key_length - query_length` and applies both window bounds and the causal constraint. Fully masked rows and empty-key segments produce zero; variable-length segments remain isolated. All six public entries explicitly accept and forward `window_size` and subsequent arguments. Standard SDPA retains its existing top-left causal contract.

A minimal CUDA13 wheel stack does not own every separately installed math library. Preloading first preserves the wheel's dependency order; if it provides no matching paths, normal library discovery is reused without claiming external libraries as wheel-owned. Before loading a freshly built or cached DSO, the cuDNN attention helper attempts optional NVRTC preloading. Older frontends without that dependency acquire no new mandatory requirement. Failures loading an existing library or helper remain visible, including ABI and unresolved-symbol errors.

## Actual verification scope

The 80 CUDA cases in public `compat/tests/torch/test_flash_attn_causal_window.py` combine the original 76 passes from `268437.0` and 4 passes from `268644.0`. The latter used one RTX 4090 with actual core `79fed6fe4f97edb47a7a19803abaddfe1270329b887d03d51f637e17eb935cda` and fallback 0. All six files being published preserve source56 bytes by SHA; the earlier 76 cases are reused within the actual impact boundary of the unrelated loading fix.

Mathematical cases explicitly disable the native Flash provider and test the public facade's generic SDPA route. Their independent NumPy float64 key-selection/softmax reference covers rectangular causal alignment, asymmetric windows, GQA, packed/varlen entries, empty segments and unchanged inputs. These results do not certify fused FA2 execution, training gradients, performance L4 or full-model L2. The original Mini4B two-helper/four-generation result from `268644.0` is reused only as existing functional L1 integration evidence, without awarding complete numerical acceptance again.

Normal CPU bootstrap/current, CPU facade, loader, structure and package checks of the new release tree are retained separately; CUDA skips are not executions. Unaffected earlier core/smoke stages are reused according to source identity and scope. The PR validation record supplies commands, results, provenance and SHA bindings.

## Reproduction and limits

```bash
JITTOR_TORCH_SHIM=1 PYTHONPATH=python python -m pytest -q compat/tests/torch/test_flash_attn_causal_window.py
JITTOR_TORCH_SHIM=1 PYTHONPATH=python python -m pytest -q tests/structure/build/test_cuda_library_preload.py compat/tests/structure/test_flash_attn_public_window_contract.py
```

Before claiming CUDA execution, complete normal bootstrap on a real device and verify the current core and fallback count. CPU CUDA skips, argument-forwarding checks and mocked DSO structure tests do not replace GPU mathematics. Raw logs, JUnit, device records and source bindings remain unversioned under `$JITTOR_LAB_ROOT`; private loader receipts, models, caches and binaries are not stored in the repository.
