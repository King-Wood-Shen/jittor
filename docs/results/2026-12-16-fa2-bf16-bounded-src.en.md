# Official FA2 SRC: bounded BF16 build mathematics and split-KV execution

- Status: bounded GPU component verification passed; CPU and package qualification of the new release tree are recorded separately in the PR.
- Date: 2026-12-16
- Base: `9896a64404ed52118a3f80b21935e9341c525e11`; three exact original files reused from GPU source tree `42e54ea08332d420e4a89d837942240bac9df017`.
- Owner: Jittor core maintainers
- Review when: the official source tag, NVCC math policy, dense split-KV parameters/lifetimes, causal/window normalization or build/import identities change.

## Repair contract

Official SRC builds retain `UNFUSE_FMA` and precise division while removing `--use_fast_math`, preserving NVCC default elementary-function and FTZ semantics. Math flags continue to participate in both low/packed binary directories and import identities, preventing silent reuse of old fast-math artifacts.

For a full-context, noncausal, unwindowed single query, the generated dense forward bridge calls official `set_params_splitkv`, retaining the allocator, heuristic and combine kernel. Local accumulator objects remain alive through the launch call. Multiple splits use the official dispatcher; other requests keep the existing dispatch. Causal specialization is captured before normalizing an unbounded window, so a zero right window does not lose the causal flag. No split count, engine or model is hardcoded.

## Actual evidence and scope

Step `268806.0` used one RTX 4090, sm89 and CUDA 13.0.88, with actual core `a89a7e1746f0f6c61900ff0976c97e9e9f8f0555bb37694a67fe80be3f18c825`. Independent read-only audit verified the normal toolchain/ABI, saved actual-compute ELF closure and fallback 0. Private tests cover only BF16 head_dim64/128 and eight forward geometries, each in separate observer-disabled, enabled and restored processes: 24 cases.

An independent float64 reference recomputed actual Q/K/V. Under the original `.03/.03` thresholds, outputs were finite with zero outside tolerance and maximum absolute error about `.006956`. All five saved array kinds matched bitwise across phases, with 80 cross-phase array comparisons. The q1 long-key cases recorded split grids `[1,16,2]` and `[1,32,2]`, both with `[1,1,1]` combine launches and return code 0; the heuristic was unchanged. This does not retroactively identify old model execution paths or establish performance L4.

The two formal nodes from `268225.0` are reused only within their original scope: `TestSDPA::test_sdpa_native_flash_attn_backward_hdim64_bf16_cuda` and `...hdim128_bf16_cuda`, inputs `[1,2,8,D]`, original forward and Q/K/V gradient assertions at `.03/.03`, 2 passed/0 skipped. They do not prove backward for the private eight geometries. Earlier compiler, admission and preparation failures remain failed records and receive no pass credit.

This is not general certification of all six Flash APIs, arbitrary shapes/dtypes, full-model L2, training L3 or L4. Claims are limited to the stated explicit official SRC, BF16 hdim64/128, private forward geometries and two formal nodes. Raw arrays, kernel launches, ELF/system-library observations and source bindings remain unversioned under `$JITTOR_LAB_ROOT`, outside the source repository; restricted loader receipts stay bound on the server.

## Maintainer re-verification

Complete normal bootstrap in isolated state/cache, configure the pinned official `JITTOR_FLASH_ATTN_JITTOR_SRC` and required capabilities, and execute the original nodes. New CPU checks cover flags, build/import identity, affected contracts, layout and full structure; CPU CUDA skips do not replace device execution. Previously passed core/smoke stages are reused only where source and scope remain unchanged, with explicit PR impact analysis. Compare actual current-base packages and mechanically generate necessary baselines, preserving upstream fixes rather than copying an old complete package baseline.
