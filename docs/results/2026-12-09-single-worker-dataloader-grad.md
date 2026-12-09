# InternVL2 分类原例的预取修复验收

- 状态：限定 CUDA 回归与原训练通过；完整结构门禁未通过
- 日期：2026-12-09
- 基线：`14ddb23eb445ad1a2b6192ecd3e5276df7beee78`
- 被测修复：`72867c3a66e3665b6427b1ba0a5619770e150257`（复用 `e3304d0b9`）
- Owner：Torch 兼容层维护者
- 复查条件：DataLoader 预取、worker 执行方式、梯度模式作用域或下游训练入口变化时

固定上游为 [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_cls.py#L44) 的 `tests/train/test_cls.py::test_mllm`。本记录只授予所列固定运行条件下的原例 L1/L3；[机器可读证据](https://github.com/JittorEcosystem/jittor-ms-swift/blob/main/support/evidence/a-cls-mllm-prefetch-fixed-20261209.json)保存源码、checkpoint 与观察器哈希。

原例保持 InternVL2-1B 精确 revision `cea8f5f32fbe0e9ed13f5a568a920a6d83bc050f`、JD 分类数据 `#500`、batch 2、梯度累积 4、一轮训练与 `save_steps=50`。独立 Native 原例 `247237.0` 直接复用。Jittor 基线 `14ddb23eb445ad1a2b6192ecd3e5276df7beee78` 仅复用公共单 worker 预取补丁 `e3304d0b9e4c139c2cfb8af5b168307305d04757`，得到受控修复提交 `72867c3a66e3665b6427b1ba0a5619770e150257`。保留此前的精确资产解析、eager overload 声明及 canonical dense GQA 条件，未新增数学改动。

| 验收项 | 已核实事实 |
|---|---|
| 原始执行 | `251685.0`，1 张 RTX 4090、8 CPU、64 GiB；正式 Step 与根作业 `COMPLETED 0:0`；原始 pytest `1 passed` |
| 完整训练 | 62 次更新、248 个 microstep；每次更新的全部 337 个优化器状态均与 global step 1…62 一致，训练入口梯度均开启 |
| 保存 | checkpoint 50/62 均有 337 份有限适配器张量；保存的 337 个优化器状态分别全部为 50/62；337/337 份适配器权重发生变化 |
| 原始推理 | 从最后 checkpoint 执行并保存 5 条结果；整个原函数前后 fallback 为 0 |
| 显存 | 1152 个整卡采样中的峰值 3878 MiB；这是采样峰值，不是性能 L4 |

首错由单卡事件屏障对照定位：Native `251665.0` 的进程 worker 与主线程训练重叠时梯度为 `[4.0]`；旧 Jittor `251665.1` 的线程 worker 在 `inference_mode` 内关闭了主线程梯度，输出不可导；修复后的 `251685.0` 梯度为 `[4.0]`、no-grad 标志为 0，且第二个样本实际执行。补丁只延后单 worker 的下一批预取。

公共 CUDA 回归在 `251700.0/.1` 覆盖 `inference_mode` / `no_grad` 与 prefetch factor 1 / 2：旧版 4/4 按预期失败，修复版 4/4 通过，17 个相邻回归通过、零跳过。更广结构套件为 1574 通过、6 失败、4 跳过，**完整结构门禁未通过**。失败涉及缺少 `asv`、既有文档/manifest/个人路径及静态登记问题；相关输入文件与基线一致，未重跑基线全套，不在本补丁中改动它们。

根作业的 derived exit 为 `1:0`，来自辅助 `251685.2` 的可选编译缓存复制文件数守卫；它在创建目标前退出，不执行 CUDA 计算，不属于正式测试 `.0`。此前 `248883.0` 的全体状态停 step 25 及 [test_llm 的更新停滞](https://github.com/JittorEcosystem/jittor-ms-swift/blob/main/support/evidence/a-cls-training-update-stall-20261209.md)继续保留；本次仅关闭 `test_mllm` 的原例训练缺陷。

不授予独立数值 L2 或性能 L4，不认证仓库当前默认依赖 pin，不外推其他模型、图像路径、TorchScript、多 worker 或整库支持。单 worker 策略也没有将原生梯度标志改为线程局部。详见[验收页](https://github.com/JittorEcosystem/jittor-ms-swift/blob/main/docs/validation-a-cls-mllm-prefetch-fixed-20261209.md)。

定向回归入口（真实 CUDA、独占编译缓存）：

```bash
JITTOR_TORCH_SHIM=1 PYTHONPATH=python python -m pytest -q compat/tests/torch/test_dataloader_single_worker_grad_cuda.py
```

发布准备阶段使用生成器重生 manifest，同时补齐三个基线已有文档的清单项；生成校验和布局门禁通过。上述完整结构套件结果保留为实测历史，未在文档/manifest 更新后重跑全套。
