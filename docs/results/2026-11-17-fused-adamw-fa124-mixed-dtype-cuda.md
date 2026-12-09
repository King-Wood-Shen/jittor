# 融合 AdamW 混合精度 CUDA 验证

[中文](2026-11-17-fused-adamw-fa124-mixed-dtype-cuda.md) · [English](2026-11-17-fused-adamw-fa124-mixed-dtype-cuda.en.md)

本记录覆盖已安装的 `fa124604ffbca11ec2236b647d0725621d5b1298` Jittor 原语。

- 父作业／Step： `188171.44`, `cscg-qh13`, 1 张 GPU、8 个 CPU、40 GB 内存; Slurm `COMPLETED 0:0` 耗时 3 秒；池 PID `3696484`.
- 已批准请求 SHA-256： `8732efe557d0e0676c3284077a767cdd13ddcee589c025c371b86577f2fab728`.
- 测试源码： `tests/optim/test_fused_adamw_device_contract.py`; Git blob `4607a6fc1cade2d714a98c7e222614a8828d9f28`; SHA-256 `119ecc81d47b1e080773c734b33f11a82a8c482e8fbdf4fb36eb18a723337e00`.
- 精确节点： `test_fused_adamw_device_contract.py::test_fused_adamw_double_bias_correction_and_physical_writes`.
- JUnit：FP32、FP16、BF16 三项通过，零失败、错误和跳过。pytest、最终门禁和整体 Step 均退出 0，fallback 计数保持 0。
- 每种精度均以独立参考值检查三次更新： FP32 `rtol=1e-6, atol=1e-7`, FP16/BF16 严格相等。检查物理 CUDA 存储、指针设备序号、精度及指针标识。输入为确定性内联张量，不使用模型或数据集。
- 已安装运行时： Python 3.11.15; Jittor 2.0.2 来自 `fa124604`; jittor-compat 2.0.2 来自 `f82913e38fbf0487e64a898449a75e1021e520c4`; jittor-ms-swift 2.0.0.dev1 来自本地 `formal-downstream` checkout; ms-swift 4.5.2 来自 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; NumPy 1.26.4; pytest 7.4.4.
- 导入前热缓存 JITTOR_HOME 全根目录基线匹配： 1113 个条目／1093 个文件, tree SHA-256 `23ada69eeb60461acceee679dc1707225f85d0842749b82e5fb41614334a5c1c`. 运行后仅原生 `jittor.lock` 内容变化（517 至 522 字节），写入门禁未发现活动持有者。未申请冷编译槽位。
- 原终端回执 SHA-256： `acb14362052e618c4e5fd6c4737f372428a414ee7098e292242b8e91e0ac3866`; JUnit: `48a157f169dc02da762637cfb6a5a9ccc5729d67416537961b04943ae727920b`; pytest 日志： `80a07ca20d7b0885691b2687148ccdbea5fe52a49f77e0c23b5b3a73b2096d40`; 完整运行校验和清单： `c90b8e118e267a3d1ed486f382437565b57ad662a9f58989116dd2453216e15b`.

保留此前 `.42` 执行器失败记录。本次不覆盖合并提交 `140ad5c52`、checkpoint 或序列化行为、Swift 训练、分布式执行或完整当前 main 运行时验收。
