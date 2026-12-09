# Prefetch repair acceptance for the original InternVL2 classification test

- Status: bounded CUDA regressions and original training pass; complete structure gate not green
- Date: 2026-12-09
- Baseline: `14ddb23eb445ad1a2b6192ecd3e5276df7beee78`
- Tested fix: `72867c3a66e3665b6427b1ba0a5619770e150257` (reuse `e3304d0b9`)
- Owner: Torch compatibility maintainers
- Review when: DataLoader prefetch, worker execution, gradient scopes, or downstream training entrypoints change

The pinned original is [`tests/train/test_cls.py::test_mllm` in MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_cls.py#L44). This record grants only L1/L3 within the exact recorded runtime. The [machine-readable evidence](https://github.com/JittorEcosystem/jittor-ms-swift/blob/main/support/evidence/a-cls-mllm-prefetch-fixed-20261209.json) retains source, checkpoint and observer hashes.

The original retains InternVL2-1B revision `cea8f5f32fbe0e9ed13f5a568a920a6d83bc050f`, JD classification `#500`, batch 2, accumulation 4, one epoch and `save_steps=50`. Native original `247237.0` is reused. Jittor baseline `14ddb23eb445ad1a2b6192ecd3e5276df7beee78` receives only public single-worker prefetch fix `e3304d0b9e4c139c2cfb8af5b168307305d04757`, yielding controlled commit `72867c3a66e3665b6427b1ba0a5619770e150257`. Existing exact-asset resolution, eager overload declarations and canonical dense GQA conditions are retained, without new mathematical changes.

| Check | Verified result |
|---|---|
| Original execution | `251685.0`, one RTX 4090, eight CPUs, 64 GiB; formal step and root job `COMPLETED 0:0`; original pytest `1 passed` |
| Complete training | 62 updates and 248 microsteps; all 337 optimizer states match every global step 1…62, with gradients enabled at every training entry |
| Saving | Checkpoints 50/62 each contain 337 finite adapter tensors; all 337 saved optimizer states respectively reach 50/62; all 337 adapter tensors change |
| Original inference | Five saved results from the final checkpoint; fallback zero before and after the entire original call |
| Memory | Peak 3878 MiB among 1152 whole-card samples; a sampled peak, not performance L4 |

An event-controlled single-GPU comparison identifies the defect: native `251665.0` retains gradient `[4.0]` while its process worker overlaps training. Old Jittor `251665.1` uses a thread whose `inference_mode` scope disables caller gradients, making the output non-differentiable. Fixed `251685.0` yields `[4.0]`, native no-grad zero, and still exercises the second sample. The patch only defers the next single-worker fetch.

Public CUDA regressions `251700.0/.1` cover `inference_mode` / `no_grad` and prefetch factors 1 / 2: all four old cases fail as expected, all four fixed cases pass, and 17 adjacent regressions pass without skips. The broader structure suite reports 1574 passed, six failed and four skipped: **the complete structure gate is not green**. Failures concern missing `asv`, existing docs/manifest/private paths and static registries. Relevant input files are unchanged from baseline; the complete baseline suite was not rerun and these unrelated files were not changed.

Root derived exit `1:0` comes from auxiliary `251685.2`, whose optional cache-copy file-count guard exits before creating its destination. It performs no CUDA workload and is separate from formal test `.0`. Historical `248883.0`, with all states stuck at 25, and the [test_llm update stall](https://github.com/JittorEcosystem/jittor-ms-swift/blob/main/support/evidence/a-cls-training-update-stall-20261209.md) remain retained. This repair closes only the original `test_mllm` training defect.

No independent numerical L2 or performance L4 is granted. Current repository default dependency pins, other models, image paths, TorchScript, multiple workers and full-library support remain unverified. Single-worker deferral does not make native gradient flags thread-local. See the [validation page](https://github.com/JittorEcosystem/jittor-ms-swift/blob/main/docs/validation-a-cls-mllm-prefetch-fixed-20261209.en.md).

Targeted regression entry point (real CUDA, exclusive compilation cache):

```bash
JITTOR_TORCH_SHIM=1 PYTHONPATH=python python -m pytest -q compat/tests/torch/test_dataloader_single_worker_grad_cuda.py
```

Publication preparation regenerates manifests, also adding three already-present baseline documents. Manifest generation and layout checks pass. The complete structure-suite result above remains the measured historical run; the entire suite was not repeated after documentation/manifest updates.
