# FA2 官方 SRC：BF16 限定构建数学与 split-KV 路径

- 状态：限定 GPU 组件验收通过；新发布树 CPU 与包审查在 PR 中单列。
- 日期：2026-12-16
- 基线：`9896a64404ed52118a3f80b21935e9341c525e11`；复用 GPU 源树 `42e54ea08332d420e4a89d837942240bac9df017` 的三个精确原文件。
- 维护者：Jittor core maintainers
- 复查条件：官方源码 tag、NVCC 数学策略、dense split-KV 参数/寿命、causal/window 归一化或构建导入身份改变。

## 修复契约

官方 SRC 构建保留 `UNFUSE_FMA` 和精确除法，去掉 `--use_fast_math`，同时保留 NVCC 默认的初等函数及 FTZ 语义。数学标志继续参与 low/packed 二进制目录与导入身份，旧 fast-math 产物不能静默混用。

生成的 dense 前向桥接对全上下文、非 causal、无局部窗口的单 query 调用官方 `set_params_splitkv`，保留原 allocator、启发式和 combine kernel；局部 accumulator 对象存活至 launch 调用返回。多 split 时调用官方 dispatcher，其余沿既有分发。causal 特化标记在无界窗口被归一化之前保存，避免右窗口为零时丢失 causal 语义。没有硬编码 split 数、engine 或模型。

## 实际证据与范围

`268806.0` 使用一张 RTX 4090、sm89、CUDA 13.0.88，实际 core `a89a7e1746f0f6c61900ff0976c97e9e9f8f0555bb37694a67fe80be3f18c825`。正常工具链与 ABI、实际保存 ELF 闭包及 fallback0 经独立只读审计。私有测试仅覆盖 BF16、head_dim64/128 的八种前向几何，分别在观察未启用、启用、恢复三个独立进程执行，共 24 项。

独立重算实际 Q/K/V 的 float64 参考，按原 `.03/.03` 阈值，所有输出 finite，越界为零，最大绝对误差约 `.006956`。三阶段五类保存数组逐位一致，共 80 次跨阶段数组比较。q1 长 key 的实际 split grid 为 `[1,16,2]` 与 `[1,32,2]`，均有 `[1,1,1]` combine launch，返回码零；未改启发式。该证据不是旧模型执行路径的追认，也不是性能 L4。

原 `268225.0` 的两个正式节点仅复用其原范围：`TestSDPA::test_sdpa_native_flash_attn_backward_hdim64_bf16_cuda` 与 `...hdim128_bf16_cuda`，输入 `[1,2,8,D]`，原前向及 Q/K/V 梯度断言，原 `.03/.03` 阈值，2P/0skip。它们不证明私有八几何的反向。旧编译器、准入或准备失败回执原样保留，不改计通过。

这不是六个 Flash API、任意 shape/dtype、完整模型 L2、训练 L3 或 L4 的通用认证。只声明上述显式官方 SRC、BF16 hdim64/128、私有八几何前向与两个正式节点的限定范围。原始数组、kernel launch、ELF、系统库观察与源绑定记录均在未版本化 `$JITTOR_LAB_ROOT`，不进入源码仓库；受限 loader 回执仅保留服务器绑定。

## 维护者复验

在独占状态与缓存中正常完成 bootstrap，设置固定官方 `JITTOR_FLASH_ATTN_JITTOR_SRC` 及所需能力后执行原节点。新 CPU 检查运行 flags、构建/导入身份及受影响契约、布局和完整结构；CPU CUDA skip 不替代设备执行。原已通过且源码/作用域未变的 core/smoke 按 PR 中明确的影响分析复用。当前真实基线包独立比较并机械生成必要基线，不覆盖上游新修复或沿用旧整份 package baseline。
