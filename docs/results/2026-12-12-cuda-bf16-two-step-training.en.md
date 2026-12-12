# CUDA BF16 two-step training and weight-adjoint validation

[中文](2026-12-12-cuda-bf16-two-step-training.md) · [English](2026-12-12-cuda-bf16-two-step-training.en.md)

- Status: source702 passed GPU regressions, both complete two-step L2 runs and SFT inference. Source0be passed native/Torch core, native focus, structure and installed packaging qualification, making the bounded C scope ready for publication. Two additional host C++ failures and complete-smoke failures/cancellation remain recorded. Commit, publication and main readback are pending; the whole framework is not claimed green.
- Date: 2026-12-12.
- Baseline: `17197d85732019a0f947324830fb3e249afdf8fd`. The accepted GPU snapshot is the 65-file bundle `702c3349906152bc298a8ae4faec1bdc41bfffcc424593b710f52de896a4f208`; the current release candidate is the 66-file bundle `0be95b8f41cbafc5fed999cb5fc7e452f069267ccccf0d17c368e8c5be8793ae`. These are change-bundle SHA256 values, not full runtime-tree hashes or the actual repair commit.
- Upstream: MS-Swift 4.5.2 at `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; Transformers 4.56.2; native numerical reference PyTorch 2.11.0+cu130.
- Device: one NVIDIA RTX 4090, actual CUDA execution, fallback count 0.
- Owners: CUDA numerics, Torch compatibility, and the FlashAttention extension bridge. Recheck after Linear layout, autocast, AD accumulation, compiler, or native-reference changes.

## Completed acceptance

The following sequential Steps in job 258905 used the accepted source702 65-file bundle. All completed with exit code 0; each GPU Step used one RTX 4090, with actual device `cuda:0`.

| Actual Step | Scope | Result |
|---|---|---|
| 258905.1 | Native shared-helper impact scope, all parameters | 67 passed |
| 258905.2 | Torch shared helpers, SiLU training and module routing | 41 passed, including 14 SiLU training and 7 module-routing cases |
| 258905.3 | Complete matched L2 for `tests/train/test_pt.py::test_pretrain_minimal` | Two training steps and two optimizer updates passed |
| 258905.4 | Complete matched L2 and original inference for `tests/train/test_sft.py::test_lora_sft_minimal` | Two training steps and two optimizer updates; all 12 inference calls completed, one result row |

Both training traces were checked for `complete=true`, `official_call_passed=true`, training and optimizer indices `[1,2]`, `failures=[]`, and fallback 0. Each step checked 336 parameters, 336 gradients, 672 finite moment states, and 336 optimizer counters advancing from 1 to 2. SFT inference additionally checked completion, 12 calls, and exit status. All 248 archived files were individually verified; archive SHA256 is `25438974b0c8f7b2610d794eedd59ee214273d211471ae63a0d5d902ac41eac3`, and the machine acceptance summary is `release-source702-258905-accepted.json`. Earlier failures, probes, and failed observation-transparency attempts remain preserved and are not counted as passes.

The source702 targeted result is 108 cases; historical results are not added to this count. The historical 60-file bundle `06a08756303e60b270c9871bdd532687265f696244fee7031fd8174085cc6bb3` passed 141 regressions in 258372.1–2, three bitwise VJP repetitions each for K11/L23 in 258372.3, and both complete L2 runs in 258372.4–5. These remain evidence within their precise scope in `natural-weight-adjoint-258372-accepted.json`. Native training and inference references were reused; source702's complete L2 runs were executed again in 258905.3–4, rather than rebinding old-source results to the new bundle. Complete L2 acceptance uses the original applicable tolerances; it does not imply bitwise identity of every training intermediate.

## Root cause and implementation boundary

The final discrepancy was in a LoRA_B weight adjoint. Qualified complete captures established bitwise-identical inputs and upstream cotangents, yet different physical GEMM layouts could land on opposite sides of a BF16 rounding midpoint. Independent K11 first-step and L23 second-step VJPs first reproduced each backend's original training result bitwise before layout comparisons. A result closer to the exact real dot product was not automatically treated as more compatible, and native outputs were not altered.

The final dW consumes original contiguous `G[R,O]` and `X[R,I]` to compute `G.T @ X`. cuBLASLt reads X as column-major `[I,R]` with `ta=N`, G as `[O,R]` with `tb=T`, and writes column-major `[I,O]`, whose storage is row-major dW `[O,I]`. This avoids the alternative physical reduction layout introduced by contiguous transposed copies. Explicit full FP32 reduction and the established no-split selection remain; tolerances were not loosened.

The adjoint remains differentiable. For an external H, its adjoints are `dG=X@H.T` and `dX=G@H`, retaining the original G/X graph dependencies and restoring the forward-captured precision. Tests cover gradient masks, AMP0/64, cold/warm modules, the real small-B dimensions, mixed HVPs through external dy, scope restoration, and exclusions. Small matrices retain their classic forward/dX and change only the weight-adjoint route. Large matrices use the canonical Lt forward/dX. Hot-module selection intentionally changes: under AMP0, a frozen x with a trainable W also returns to the canonical route so that the shortcut cannot bypass the new dW. This must not be described as preserving every previous hot-forward route.

The same snapshot includes other fixes needed by the complete traces:

- BF16 nonleaf activation contributions use a per-backward static ready rank while retaining sequential BF16 rounding. Native default entry points, callback order, and leaf-parameter accumulation remain. This is not a replica of the full multithreaded Torch engine.
- CE autocast FP32 boundaries, ordered row statistics, and qualified target-operation rounding; SiLU retains its existing forward and uses the verified FP32 opmath evaluation order in backward, with higher-order connectivity.
- Bounded CUDA BF16 training/inference RMS statistics, direct rsqrt, and square/scale adjoint rounding boundaries; no extension of the claim to all dtypes, layouts, or legacy backends.
- CUDA fused scalars are materialized according to the actual allocator: device allocations use same-stream single-thread initialization, while real CPU scalars retain legal host memcpy. Writes for internal scalars without storage and duplicate stores in consumer kernels are removed, avoiding null writes and thread races. Affected fusions use a new cache key.
- Ordered CUDA BF16 GQA `sum_out` in the FlashAttention bridge, together with actual-input, lifetime, and extension-resource binding.

The complete traces validate this combination. Historical component evidence is reusable only within its precise scope. The existing `JT_LT_CHOICE` stderr diagnostic comes from previously committed code and remains unchanged; no diagnostic cleanup altered the accepted snapshot for this report.

## Release structure failures and revalidation scope

Release structure checks had eight failures, repaired at their actual causes: the gradient inventory now lists 11 existing implementations and real CUDA reference tests; the isolated deployment probe uses the child-process interpreter/environment helper while retaining `-I -S` and the original discovery-without-framework-import assertions; duplicate test utilities use shared helpers; SiLU removes eager backend registration, lazily imports the same implementation inside BF16 calls, and moves the same training guard outside the narrow branch; the nox image fixture matches the current environment contract. Scanners, formulas, gradients, original test assertions, and numerical thresholds were not relaxed.

Relative to the historical 60-file bundle, runtime changes in source702's 65-file bundle are limited to SiLU initialization timing and equivalent branch organization. All backend CUDA/C++ formulas and gradient sources are unchanged. All parameters of the 15 test functions affected by shared helpers were revalidated, together with complete SiLU training and module-routing tests. Because initialization and branching still change release source, both complete candidate L2 runs were also repeated, retaining native references. Structure repairs do not substitute for terminal results of the complete CPU release gates.

## Original cases, precision, and release boundary

Matched traces retain the original model, BF16 dtype, two-step configuration, reentrant checkpointing, actual batches and dropout masks, assertions, and applicable tolerances: `rtol=1.3e-6, atol=1e-5` for FP32, and `rtol=.016, atol=1e-5` for BF16. Candidate and native references disable TF32. BF16 GEMMs use full FP32 reduction, and the selected strict Lt routes do not use split-K. Matching fixtures support cross-framework numerical comparison; early diagnostic stops, smaller inputs, or extra observations are not official acceptance.

The optimizer `step` has an explicit representation difference: a zero-dimensional CUDA FP32 Tensor natively versus a Python float in the candidate. Acceptance for this field checks only a finite, exact integer counter advancing `1→2`; it does not claim identical state API types. Types, shapes, devices, and original numerical tolerances for moments and other states remain checked, and unknown fields are rejected. The step representation exception does not extend to those fields.

To recheck, rebuild complete two-step traces for the two upstream node IDs using the frozen combination. Check initial parameters/buffers, batches, masks, forwards, gradients, actual optimizer inputs, states and updates, plus all SFT inference calls. A bare node run or an isolated VJP alone does not reproduce this L2 conclusion.

No explicit L4 performance requirement applies here. Timing serves scheduling only, with no throughput or speedup claim. Historical CPU job 258448 recorded 328 passed, 45 skipped, 1 xfailed for core, but the job timed out; retain it as history only. Skips/xfails are not passes.

## CPU execution facts and bounded release qualification

The following qualified stages used current source0be (66 files) and ran on CPU with zero GPUs per Step. The site's required one-GPU job allocation does not count as GPU computation. Original assertions remain, and skips/xfails are not passes.

| Actual Step | Scope | Result |
|---|---|---|
| 259526.1 | Pure-native core; startup probe excludes Torch compatibility and eager FSDP loading | 98 passed, 44 skipped, 1 xfailed |
| 259591.1 | Six original files for native isolation, view ownership, storage layout, FSDP, ZeRO and sharded checkpoint | 159 passed, 0 skipped |
| 259591.2 | Torch core | 230 passed, 1 skipped |
| 259591.4 | Structure | 1743 passed, 4 skipped |
| 259591.6 | Packaging | sdist/wheel audit, outside-source installed CPU core selftest and core/compat Torch backward passed |

All 38 files in the 259526 archive were verified individually by SHA; archive SHA256 is `4806226f4ec94b660245a810b80d033626a76f20e598f2ab42bbcad58b6ecead`. The 259591 archive SHA256 is `6553fbd14feb9c917c7b8ea0bafeaa06918579763b8025cb854dfd33d8bc3604`. Only these actual successful stages are accepted; neither entire job is described as passed. The external CPU launcher clears native activation environment keys and inherited CUDA strict settings. Duplicate explicit pytest-timeout registration was removed while retaining the installed dependency, `--timeout=900` and the original completion checker. No framework change or deletion of imported modules was used to repair the environment.

Historical job 258975 retains its command results: core Step 258975.1 recorded 328 passed (98 native selections and 230 Torch selections), 45 skipped, 1 xfailed; structure Step 258975.3 recorded 1743 passed, 4 skipped; packaging Step 258975.6 exited 0 with installed selftest and core/compat Torch backward checks. Its 40-file archive SHA256 is `c90516768adc2501ecd35504731664d571c13190f85a8e26235a3cfc99bec1ec`. However, the CPU driver's global `JITTOR_TORCH_RUNTIME_ROOT` activated the Torch environment for native selections. Those selections and corresponding purported native installation checks therefore do not establish pure-native passes. Successful commands do not remove the mode boundary. Source702 GPU job 258905 already used an explicit Torch-compatible configuration; the CPU-mode correction does not revoke that GPU evidence.

Complete smoke job 259068 ended `FAILED 1:0`. The first native session recorded 4485 passed, 18 failed, 87 errors; Torch recorded 5259 passed, 17 failed, 2283 skipped, 1 error. Correct-environment complete native supplement Step 259068.45 was reclaimed when the batch ended, `CANCELLED 0:15`; it is neither complete nor passed. The job allocated 1 GPU while CPU smoke Steps allocated 0 GPUs. Cache restoration grants no acceptance credit.

Bounded diagnostics remain separate: removing native activation keys prevents extrapolation from the earlier 258975 environment. Steps 259068.37 and 259068.41 each passed 2 original assertions; Home/worker assertions and wait limits were not changed. Step 259068.40 reproduced the original concat failure `1 != 3` on independent Git17197, pure native and an exclusive cache. Step 259068.44 showed materialized copy behavior on both default native and Python fallback paths, without importing Torch. This native CPU test/storage contract mismatch is recorded as [KI-TEST-020](../../agent/manuals/known-issues.md), outside C's 103 MS-Swift identifiers; it was not introduced by C's change.

Torch first errors are classified by evidence: 3 missing pybind11 headers and 4 unguarded hard-coded CUDA cases selected in the CPU gate (including Parameter construction before extension return assertions). Autocast linear already returns FP16; its failure is the dtype string prefix. Integer sqrt passes dtype checks; its pinned reference differs from correct FP32 rounding by 1 ULP. The BF16 tuple-getter and to_empty value-preservation assertions disagree with unchanged implementations. Warmed alias/structure module-graph failures match existing KI-COMPAT-026; bootstrap and vLLM teardown still require isolated state evidence. Unchanged source or an existing issue clue is not a completed old-baseline execution for every node; do not label all 17 failures and 1 error as proven baseline results.

Both original CPU methods in additional host C++ Step 259591.7 failed, with zero skips: in the deliberately CPU-only build, the extension bridge requires a CUDA architecture before compiling either client. These raw failures remain failures, not passes or skips. The exact pybind11 3.0.1 header asset does not remove that architecture prerequisite.

Single-GPU CUDA ABI evidence 255417.3 remains reusable for the relevant unchanged functions and identical `3eebca4e…` header: 14/14 passed, including 7/7 dispatch cases, fallback 0. Its C++ file was `4bca35a9…`, versus current `b7b848e9…`; the exact delta only inserts the CUDAGuard include and bounded BF16 sum_out path, leaving original dispatch/Parameter conversions unchanged. Actual GPU training separately covers the added branch. The old Step is not an execution of the entire current b7 file and does not establish a full rerun of current C++ tests.

## Current 66-file candidate and publication state

Relative to GPU source702, runtime changes in `0be95b8f…` only replace three checkpoint/loss `amp_reg=0` expressions with existing `jt.amp_flags.disabled=0`. Resolving that existing constant to zero leaves the remaining AST identical, preserves formulas and `auto_mixed_precision_level=0`, and passes the original scanner. TestFindBlas additionally uses a temporary controlled CPU DSO fixture; the original three rejection assertions retain identical bytes and AST. Actual Linux compilation/loading proof is retained. All CUDA/C++ source bytes equal GPU source702. These are explicit equivalence and fixture boundaries, not new GPU executions.

All four core/compat sdists/wheels were built from an independent 66-file source snapshot and passed strict archive audits. Runtime files match source bytes; core wheel scope stays 9 added / 6 removed / 47 content, with only checkpoint/loss hashes changed among 47 content entries and every derived RECORD member verified. Build/archive validation and the outside-source installation acceptance in 259591.6 are recorded separately.

The necessary CPU qualification stages now have the actual successful results above; they do not override the additional host C++ failures or complete-smoke failures/cancellation. C retains 103 tracked identifiers and 35 applicable GPU nodes: 33 precisely scoped historical CUDA results are reused, and the two added complete L2 runs are 258905.3–4. GPU execution remains bound to source702. Applicability to source0be follows the equivalent expressions, unchanged CUDA/C++ sources and CPU fixture audit above; it is not presented as a GPU rerun of the new bundle. The bounded C scope is ready for publication. Actual final commit binding, normal publication and main readback remain pending, and the whole goal is not closed.

CPU-only official models are not supplemented, and the scope does not expand to all Jittor tests. Inspected local rules contain no blanket requirement that every pre-existing unrelated CPU smoke failure prohibit bounded C publication. KI-TEST-020, remaining smoke failures and the host C++ architecture limit remain visible. No all-green smoke, fully certified default installation or unconditional whole-package release is claimed. This work does not include a tag or PyPI release.
