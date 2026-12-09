# 自定义 Torch 优化器兼容与 GaLore 集成

[中文](2026-11-06-custom-torch-optimizer-compat.md) · [English](2026-11-06-custom-torch-optimizer-compat.en.md)

固定 ms-swift 的 GaLore AdamW 继承 `torch.optim.Optimizer`，向 `super().__init__(params, defaults)` 传入字典。在 Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf` 固定版本上，兼容前端将该字典传给原生数值学习率初始化器，随后 Swift 构造 `LambdaLR` 时在训练前报 `dict * float`。

兼容前端现在在 Torch API 边界处理自定义 Optimizer 的 defaults 和 state，原生命名优化器继续使用数值学习率初始化路径。真实 CUDA 集成还发现 Swift 的 GaLore AdamW 更新会调用 `Tensor.addcmul_`，此前 shim 只有非原地 `addcmul`；现已通过既有的存储保持原地操作实现 `Tensor.addcmul_`。

## 验证

- `compat/tests/torch/test_optimizer_subclass_protocol.py`: 在 RTX 4090 / CUDA 12.2 / SM89 上 7 项通过、0 跳过。
- 固定下游节点 `tests/integration/test_galore_cuda.py::test_galore_optimizer_projects_and_updates_selected_weights`: 在 `cscg-qh04` 的 Slurm 157345 中 1 项通过，耗时 2:05；保留原测试源码与断言。
- 两步训练的 loss 为 0.0587035939 和 0.0573004968。168 个目标参数的梯度均有限且非零，权重均发生变化。rank-8 动量形状为 `(896, 8)`, `(8, 896)`, `(4864, 8)`, and `(8, 4864)`.
- Jittor 始终使用 CUDA，backend fallback 保持 0。生成 `checkpoint-2`，其中 16 个文件的哈希已与结果回执独立核对。
- CUDA `numpy_code` 的 SVD 需要 CuPy；最终尝试使用隔离的 `cupy-cuda12x==13.6.0` 与 `fastrlock==0.8.4` 目录。固定 Jittor 安装保持不变，复用其现有 CUDA 缓存。

完整原始失败轨迹、中间尝试及最终结果回执保存在下游工作区 `artifacts/cuda-adaptation-board/evidence/CUDA-06/test-acceptance/galore/`.

范围限定于该固定、非量化的 FP32 Qwen2-0.5B 配方。未测试 Q-GaLore、其他精度、设备或更广工作负载。
