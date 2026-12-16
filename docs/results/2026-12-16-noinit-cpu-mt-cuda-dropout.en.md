# Bounded NoInit, CPU MT and CUDA dropout component acceptance

- Status: bounded components accepted; CPU release qualification combines the original broad gates with exact targeted revalidation. Both original smoke runs remain FAILED; no single green whole-smoke run is claimed.
- Date: 2026-12-16; owners: core and compatibility maintainers.
- Release base: `0d92c923943ac3887c3dc9ccfe2ee5133bb3eb5d`; experimental source: v5 tree `d95ca7246cd7a9784859b3102c2640ae49446882` (base `9896a644`). The port preserves later FA2 repairs. The experimental tree is not an installable commit and certifies no default downstream dependency installation.
- Recheck when constructor initialization hooks, CPU engine/state encoding, dropout owner/Philox spans, scaling or device dispatch changes.

## Contracts

Torch constructors initialize through public nn.init hooks, respecting HF no_init_weights and the Accelerate construction protocol. nn.init is the installation owner's replaceable module; patching it does not mutate Native jittor.init. NoInit does not imply complete meta-operation or arbitrary model-loading support.

Core adds an optional CPU MT19937 engine and explicit Fisher-Yates randperm; Torch CPU generators/default CPU randperm select this path. Native Jittor retains its default engine and argsort randperm. Targeted tests constrain state validation and consecutive mixed draws. This does not claim comprehensive CUDA randperm bitwise compatibility with PyTorch.

For contiguous FP32 CUDA inputs, Torch dropout selects a shared-owner Philox keep-mask, reserves spans in call order, and scales by FP32 reciprocal multiplication, preserving gradient and explicit state/replay semantics. Other dtypes/layouts and CPU retain their previous implementation without a PyTorch bitwise-parity guarantee. Native jittor.nn.dropout is not replaced. No-training, p=0 and empty-input boundaries remain; inplace=True is explicitly unsupported.

## GPU components and original-model prefix

`269209.0`: one RTX 4090, normal genuine CUDA build/current admission; 32 public CUDA dropout cases passed with zero skips. All 125,440 original FP32 activation values in `[1,140,896]` match independent Native references bitwise under frozen-input, gradient-input and no-grad-context conditions. Gradients, RNG spans/replay, physical device and absence of NativeTorch computation are verified. Actual core SHA256 is `33770b70d1b3524fd0e76c5f678bfb03c3e5be0365ecf52e28e478aacf656a38`; four external archives passed hash verification. This accepts components and the original activation, not complete model training/export.

Earlier NoInit evidence `268269.0` covers 336 tensors and 4,399,104 FP32 values bitwise equal to the original reference, reused only for corresponding constructor source and inputs.

Candidate3 `269539.0` reached the first q_proj LoRA dropout in the original SFT on one RTX 4090, retaining original configuration and Trainer arguments, with each side's own controls passing. Seven arrays are bitwise equal: dropout input/output, attention_mask, input_ids, labels, num_items_in_batch and CPU sampler permutation; each dropout endpoint contains 125,440 values. Only the CPU sampler device ordinal uses None versus -1 encoding. Native `268875.0` is reused without rerunning Native. Actual core SHA256 is `346f1aae7fbf83f7f85f4594eb2091fcc6407b6aa12d7ea9791e92356fe43b04`; four archives passed verification. Server independent-audit SHA256 is `e1b97ba32f04e210116edf0b8e227266dd82453094311e7da134d3098d28bee4`. Optimizer updates are zero: acceptance ends at this training prefix, with no complete L2, training L3, performance L4 or complete official-node credit. [Downstream PR52](https://github.com/JittorEcosystem/jittor-ms-swift/pull/52), main `95c375dcb1446842978e0222caa0b8b59709e2d4`, records that bounded evidence; it does not publish the experimental core or change default dependency pins.

## CPU release qualification and retained failures

Normal Native/Torch CPU bootstrap, fresh-current and mode-identity checks pass. Without cmake, the stock path retains optional oneDNN unavailability without downloading or disabling the library. The full structure gate is not globally bypassed with NoBuild.

| Scope | Actual result |
| --- | --- |
| Native CPU MT | 40 passed, zero skipped |
| Torch generator/state | 30 passed, 27 skipped |
| Real HF 4.56.2/Accelerate 1.16 NoInit + CPU dropout | 27 passed, zero skipped (16+11) |
| Layout and both complete structure roots | layout passed; 1731 passed, six skipped |
| Standard two-mode core | Native 98P/44 skipped/1 xfailed; Torch 230P/1 skipped |

Original Native smoke remains **1 failed, 4631 passed, 2783 skipped, 332 deselected, five xfailed**: newly declared cpu_randperm lacked a matrix probe. A real CPU MT probe checks two seed42/n19 permutations against the existing independent Native fixture, dtype, state advancement/restoration, and absence of default-owner consumption. The new parameter node and original failed node execute as 2P0skip; declaration/deadweight then execute as 2P0skip, with one overlapping node. Original assertions and REQUIRE_EXECUTION=1 remain. The original whole run and completion sentinel stay FAILED; applicable passed mathematics is reused because runtime bytes are unchanged.

CUDA-only curand_dropout_keep has Philox reservation, launch-alignment and owner-state semantics without a declared same-protocol CPU owner. A cross-backend single-value oracle is inapplicable; the matrix states this exact reason and assigns the unloaded library through its curand prefix. **The generic CUDA numerical matrix was not run.** The 32 CUDA cases, original activation and gradient/counter qualification above retain their separate scope.

Original Torch smoke remains **21 failed, 5392 passed, 2428 skipped, 1593 deselected**. All 21 fail during host-fixture setup while AST-extracting the removed private _GuardedInit; case bodies did not execute. Same-runtime source-fixture controls yield base0d92 21P versus 21 corresponding setup errors for the original candidate fixture. Only the fixture changes to the current public replaceable nn.init module. Original HF source hashes, descriptors/contexts, exception restoration, wrong-version controls and every test-method/assertion AST remain; adapter production is unchanged. The original 21 nodes execute as 21P0skip, collected=executed=21, exit=0. The original whole FAILED result stays intact, and applicable 5392 passes are reused. **Fake host fixtures grant no Tensor/device credit**; real initialization is constrained separately by NoInit27 above and CUDA336.

An external test capsule previously passed two mathematical assertions but exited 1 because its file was outside repository execution scope. That attempt stays failed and adds no acceptance. Qualified revalidation uses a complete genuine Git test checkout and the project's supported second-copy mechanism: explicit JITTOR_SOURCE_ROOT names the genuine a38d runtime, while test helpers/fixtures come from the complete derived checkout. Every runtime source domain is bytewise equal to a38d, with normal NoBuild=0. Only test metadata, fixture and paired reports change; accepted GPU mathematics is untouched and no new ABI is invented.

Historical failures, including v5 structure 1730P/1F/6skip and its exact MANIFEST rerun, remain retained. Normal four-package builds, actual-current-base member comparisons, exact source hashes and raw external evidence hashes are summarized in the PR. CPU skips establish no CUDA/ROCm/NPU acceptance. This release preparation adds no GPU experiment, complete Swift node, model L2, training L3 or performance L4. Reproduction keeps the original selections and assertions:

```bash
python tools/run_test_suite.py --tier core --backend cpu
python tools/run_test_suite.py --tier smoke --backend cpu
bash tools/check_repo_layout.sh
JITTOR_TORCH_SHIM=1 PYTHONPATH=python python -m pytest -q tests/structure compat/tests/structure
```
