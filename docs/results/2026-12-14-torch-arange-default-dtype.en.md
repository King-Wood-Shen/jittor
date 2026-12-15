# Torch arange default dtype: directed CPU/CUDA regressions passed

- Status: Component validated; full-model numerical acceptance remains open
- Date: 2026-12-15
- Baseline commit: `c9f110a6e9b49687568ae68274e955a14ce1a5a3`
- Owner: A group / Torch factory compatibility maintainers
- Review when: constructor dispatch, default dtype, scalar Tensor or native arange changes

Original GPTQ diagnostic264055.0 produced int32 indices with correct values0–29; its int64 observer guard failed. Independent Native264143.0 showed byte-identical floating values at37 boundaries. This integer contract defect is not established as the cause of full-model floating-point divergence; original model L2 failures remain.

The [PyTorch2.11 contract](https://docs.pytorch.org/docs/2.11/generated/torch.arange.html) infers the default floating dtype when any start/end/step is floating, otherwise int64; explicit None requests inference. The fix infers dtype in the public Torch factory adapter and delegates to existing native arange. Var handling reads dtype metadata only, adding no item/cpu/numpy/sync. Explicit dtype and native Jittor defaults retain their behavior.

Actual validation:

- Candidate266440.0: one RTX4090;87 CUDA factory tests passed, zero skips/errors/fallbacks, exclusive cold cache. Actual core and jit_utils ELF hashes are recorded. All8 raw files/118162bytes independently verified by size and SHA.
- Genuine Native265729.0: Torch2.11.0+cu130, one RTX4090;32 CUDA dtype/value contracts passed, no Jittor import.
- Mac ARM64: the same three Python files on a baseline additionally containing the Mac ABI fix passed88 factory and31 adjacent dtype tests; one overlaps, yielding118 unique tests. Native Jittor arange is int32, public Torch arange int64, identical values, zero fallback. This does not validate the unmodified baseline on Mac.
- Previous265697.0 failed before collection due to the runner's Pytest hook argument name. Zero tests executed. Only the runner was corrected before retrying CUDA; the old failure is retained.

Original logs, hash manifests and reproducible runners remain outside the source checkout and are unversioned. No model download/checkpoint is needed. Runtime is scheduling information, not L4 acceptance.

Release boundary: directed CPU/CUDA component validation passed; baseline/platform structural failures are recorded separately, without claiming a green repository. Official GPTQ model L2/L4 remain open. Large-integer and negative-step native arithmetic are not newly claimed fixed; other devices are unverified.

The source structural gate recorded1545 passes,16 failures and23 skips. All16 failing nodes failed again on unchanged baseline6bdefc37 in the same Mac environment after temporarily restoring the three original files; the patch was then restored byte-for-byte. No Candidate-only structural failure was found; the full gate remains failed. Existing failures include orphan documentation, private paths, environment registration, affinity/OpenMP, missing asv and header compilation. They are not bulk-modified by this fix. Repository layout and paired-document governance passed.
