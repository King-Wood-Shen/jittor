# Qwen2 loss_scale=all 限定 CUDA 回归

[中文](2026-11-17-swift-loss-scale-qwen2-bounded-cuda.md) · [English](2026-11-17-swift-loss-scale-qwen2-bounded-cuda.en.md)

本记录记载一项严格的公开 Swift 插件回归，不改变整体 CUDA 支持状态、当前 main 运行时状态或 151 项任务基线。

- 父作业／Step：188171.36；Slurm COMPLETED 0:0；1 张 RTX 4090；29.44 秒。
- 请求 SHA-256： 2324a756763acd7b0c2152981bb9a2d14b0054c3dd026d6dd877e5a730f47989.
- 精确 pytest 节点： `test_loss_scale_qwen2_cuda.py::test_public_loss_scale_all_qwen2_cuda_one_step`.
- 结果：pytest/JUnit 1 项通过、0 失败、0 跳过，退出 0。
- 配置：Qwen2-0.5B、FP32、公开 Swift `loss_scale=all`、LoRA、1 次优化器更新。
- 运行时： Python 3.11.15; Jittor 2.0.2; jittor-compat 2.0.2; jittor-ms-swift 2.0.0.dev1; ms-swift 4.5.2; Transformers 4.56.2; datasets 3.6.0; pytest 7.4.4; PEFT 0.17.1. 已安装核心树 SHA-256 `9b50aad827c416db48307beeb380333c726ef7803529e960e6e2923ad5c64fcb`. 下游 checkout 为 `f5c8e713d59e63499fdac6d5bab0bb50813a7f00`, 本地修改涉及 `compatibility.json` 与 `support/training-protocol.json`。 本结论限定于该已安装组合的回归，不构成完整当前 main 运行时验收。
- 公开 Swift 源码提交： `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; `examples/train/plugins/loss_scale.sh` SHA-256 `1cc1b9efa4785cbcf0331e77c99798993fff9e387e292a7afa49ef4ed75671a3`.
- 测试 SHA-256 `b48a511e3a6019e164e5454a4a7ac43e60c7199299565fe26fd4d55c1e6d3d8c`; 回调 SHA-256 `b88282af416301dbe9cdf9b298ecb8815d32d045beebb7365090f1064e6632b8`.
- 模型标识： Qwen2-0.5B config SHA-256 `b2388df676bbbe4f6aae6b617bdfa6e7c471c7a5b23862baae3dfbf85a5fe9ef`; 权重 `9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad`; tokenizer `f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8`. 固定样本 SHA-256 `9d08dc91615e0b52ce12442cc2ea6771a1ed38b3881391ab60bd419bda92ee1d`.
- 严格检查通过：实际 CUDA:0；loss-scale 策略为 `all`；LoRA 梯度及更新有限且非零；优化器仅包含 LoRA；冻结基座不变；global step 1 产生有限且适配器非零的 checkpoint；fallback 保持 0。
- 缓存安全：含 1748 个文件的完整 Jittor 树保留 SHA-256 `83dd9726d3d6876bef45d39c2facfc78a3620d39c55ba78e693d8307ac04bf11`; 独立的 24 文件 torch-shim 树保留 SHA-256 `c4cff7c6a934d7e42b42617c9afa90f9f125971ebc49405285c59572b08da798`. 二者在导入前、导入后及 pytest 后均严格不变。
- 原回执 SHA-256： `250088c46c2ce1fdce1a1bc33ce62c55a90f43e7689bc0bb927e93b0b3d92d14`.
- 原 pytest 日志 SHA-256： `82d9fdc80834fe6c373539b54844c58da68f5eb35e064cfd9a0a500b66220efc`; JUnit SHA-256: `62c7103fd718325712cb4839ff999bba7153b5e4da03bc29a8d64dc5c4ab7226`; 训练轨迹 SHA-256： `d3ad1e8acf3bfe4c66dbadfed8b906a8cbf2ff83d6300b914163e8130efd6498`; 插件轨迹 SHA-256： `e5495c53fa24e279dca23a1b2853621cf0ed32fa6b6810f445e4a8e74534da0f`.

未覆盖：其他模型规模、精度、loss-scale 模式、优化器步数、分布式执行及当前 main 的完整运行时。此前 R2 失败保留；本结果不重训或替代其他配置。
