# 公开 Flash 窗口与 cuDNN helper 的 NVRTC 加载

- 状态：限定组件 CUDA 验证通过；发布 CPU 与包审查结果在 PR 中单列。
- 日期：2026-12-16
- 基线：`ec41093a8083877fb030bdaba026d7b600cd7263`；复用组件源树 `88fbe72c80900ab1099965f67e018cafae811388` 与 `56ccac15cb9a32099e079fa5abe927c60a7d8982`。
- 维护者：Jittor core maintainers
- 复查条件：公开 Flash 参数、SDPA mask 语义、CUDA wheel 库发现或 cuDNN frontend helper 加载改变。

## 原因与契约

公开 Flash facade 的通用 SDPA 路径曾直接沿用标准 SDPA 因果语义，遗漏 FA2 >=2.1 的右下对齐及窗口参数。现在在 facade 边界将每个 query 对齐到 `row + key_length - query_length`，应用左右窗口与 causal 约束；全遮蔽行及空 key 段输出零，变长段之间隔离。六个公开入口显式接收并转发 `window_size` 和后续参数。标准 SDPA 的左上因果契约保持原义。

CUDA13 minimal wheel 不拥有独立安装的全部数学库。库预加载先用 wheel 的依赖顺序；没有匹配路径时复用正常库发现，不将外部库宣称为 wheel 所有。cuDNN attention helper 在加载新编译或已缓存的 DSO 前，尝试可选 NVRTC 预加载。旧 frontend 不依赖 NVRTC 时不新增强制依赖；实际找到的库或 helper 加载失败仍直接报告，不吞 ABI 或符号错误。

## 实际验证范围

公开 `compat/tests/torch/test_flash_attn_causal_window.py` 的 80 个 CUDA 用例由原件组合：`268437.0` 的 76P 与 `268644.0` 的 4P。后者在一张 RTX 4090 上使用实际 core `79fed6fe4f97edb47a7a19803abaddfe1270329b887d03d51f637e17eb935cda`，fallback 为 0。六个待发布文件逐 SHA 保留源树 56 的原字节，前 76 项按无关加载修复的实际影响范围复用。

数学用例显式关闭 native Flash provider，验证公开 facade 的通用 SDPA 路径；对照为独立 NumPy float64 key-selection/softmax 实现，覆盖非等长 causal、非对称窗口、GQA、packed/varlen、空段及输入不变。它们不证明 fused FA2 执行、训练梯度、性能 L4 或完整模型 L2。原 Mini4B 两 helper 四次生成在 `268644.0` 的功能结果仅作为既有 L1 集成证据复用，不重新授予完整数值验收。

新发布树的正常 CPU bootstrap/current、CPU facade、加载器、结构和包审查单独留存；不把 CUDA skip 计为执行。未受影响的原 core/smoke 阶段按源码与作用域复用，具体命令、结果、来源与 SHA 由 PR 验证记录给出。

## 复现与边界

```bash
JITTOR_TORCH_SHIM=1 PYTHONPATH=python python -m pytest -q compat/tests/torch/test_flash_attn_causal_window.py
JITTOR_TORCH_SHIM=1 PYTHONPATH=python python -m pytest -q tests/structure/build/test_cuda_library_preload.py compat/tests/structure/test_flash_attn_public_window_contract.py
```

声明 CUDA 执行前须在真实设备正常完成 bootstrap 并核实 current core 与 fallback。CPU 运行的 CUDA skip、只读参数转发测试及模拟 DSO 结构测试均不替代 GPU 数学执行。原始日志、JUnit、设备与源绑定记录位于未版本化的 `$JITTOR_LAB_ROOT`；仓库不保存私有加载回执、模型、缓存或二进制。
