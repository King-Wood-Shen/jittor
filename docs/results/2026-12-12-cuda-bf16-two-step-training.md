# CUDA BF16 两步训练与权重伴随验证

[中文](2026-12-12-cuda-bf16-two-step-training.md) · [English](2026-12-12-cuda-bf16-two-step-training.en.md)

- 状态：source702 的 GPU 定向回归、两项完整两步训练 L2 和 SFT 推理通过；source0be 的 native/Torch core、native focus、structure 与安装 packaging 资格检查已通过，C 限定范围具备发布资格。两项额外 host C++ 检查失败、完整 smoke 失败／取消均保留。提交、发布与 main 回读尚未完成，不声明整框架全绿。
- 日期：2026-12-12。
- 基底：`17197d85732019a0f947324830fb3e249afdf8fd`。GPU 已验收快照为 65 文件包 `702c3349906152bc298a8ae4faec1bdc41bfffcc424593b710f52de896a4f208`；当前发布候选为 66 文件包 `0be95b8f41cbafc5fed999cb5fc7e452f069267ccccf0d17c368e8c5be8793ae`。两者均为变更包 SHA256，不是完整运行时树哈希或真实修复提交。
- 上游：MS-Swift 4.5.2，提交 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`；Transformers 4.56.2；原生数值参照为 PyTorch 2.11.0+cu130。
- 设备：单张 NVIDIA RTX 4090，真实 CUDA 执行，fallback 计数为 0。
- 维护范围：CUDA 数值、Torch 兼容层及 FlashAttention 扩展桥接。Linear 布局、autocast、AD 累加、编译器或原生参照变更时需复查。

## 已完成的实际验收

已验收的 source702（65 文件）在作业 258905 中顺序完成下列 Step，均为 `COMPLETED`、退出码 0；每个 GPU Step 在 RTX 4090 上使用 1 张卡，真实设备为 `cuda:0`。

| 实际 Step | 范围 | 结果 |
|---|---|---|
| 258905.1 | 原生共享 helper 影响范围，全参数 | 67 项通过 |
| 258905.2 | Torch 共享 helper、SiLU 训练与模块路由 | 41 项通过，其中 SiLU 训练 14 项、模块路由 7 项 |
| 258905.3 | `tests/train/test_pt.py::test_pretrain_minimal` 完整匹配 L2 | 两次训练、两次 optimizer 更新，完整通过 |
| 258905.4 | `tests/train/test_sft.py::test_lora_sft_minimal` 完整匹配 L2 及原推理 | 两次训练、两次 optimizer 更新；12 次推理调用完成，结果 1 行 |

PT/SFT 两份训练轨迹均核对 `complete=true`、`official_call_passed=true`、training 与 optimizer 索引均为 `[1,2]`、`failures=[]`、fallback 为 0。每步核对 336 个参数、336 份梯度、672 份有限 moment 状态，以及 336 个 optimizer 计数从 1 到 2。SFT 推理记录另核对完成标志、12 次调用及退出码。归档共 248 个文件已逐项校验，归档 SHA256 为 `25438974b0c8f7b2610d794eedd59ee214273d211471ae63a0d5d902ac41eac3`；机器验收摘要名为 `release-source702-258905-accepted.json`。早期失败、探针及观察透明性失败均保留，不能混入通过数。

source702 定向结果为 108 项，不与历史结果相加。历史 60 文件包 `06a08756303e60b270c9871bdd532687265f696244fee7031fd8174085cc6bb3` 在 258372.1–2 的 141 项定向测试、258372.3 的 K11/L23 各 3 次逐位 VJP，以及 258372.4–5 的两项完整 L2，仍作为其精确适用范围内的证明保留于 `natural-weight-adjoint-258372-accepted.json`。原生训练与推理参考直接复用；source702 的完整 L2 已在 258905.3–4 重新执行，没有将旧源码结果改绑到新包。完整 L2 按原适用容差判断，不表示所有训练中间量都逐位相同。

## 根因与修复边界

最终剩余差异位于 LoRA_B 权重伴随。在合格的两侧完整捕获中，真实输入及上游 cotangent 逐位一致，而不同 GEMM 物理布局仍可在 BF16 舍入中点两侧给出不同结果。首步 K11 与第二步 L23 的独立 VJP 均先逐位复现各自原训练结果，随后才比较布局。更接近实数精确点积不能自动视为更兼容，也没有修改原生参照输出。

最终 dW 使用原始连续 `G[R,O]`、`X[R,I]`，计算 `G.T @ X`。cuBLASLt 按列主序读取 X 为 `[I,R]`、`ta=N`，读取 G 为 `[O,R]`、`tb=T`，输出 `[I,O]` 的内存对应行主序 dW `[O,I]`。它避免复制转置后的另一种物理归约布局，保留显式 FP32 全归约及既定 no-split 选择；没有以放宽容差解决差异。

权重伴随保持可微：对外部 H，其伴随为 `dG=X@H.T`、`dX=G@H`，保存 G/X 原图依赖并恢复 forward 捕获的 precision。定向测试覆盖梯度 mask、AMP0/64、冷热模块、真实小 B 矩阵、外部 dy 的混合 HVP、scope 恢复及拒绝条件。小矩阵保留原 classic forward/dX，只接入权重伴随；大矩阵继续使用 canonical Lt forward/dX。热模块的入口选择有意改变：AMP0 下即使 x 冻结，只要 W 需梯度，也回到 canonical 路线，防止快捷路径绕过新 dW。不能将其概括为所有既有热前向路线不变。

本快照也包含完整轨迹所需的其他修复：

- BF16 非叶激活按本次 backward 的静态就绪 rank 确定贡献累加次序，保持逐次 BF16 舍入；原生默认入口、callback 次序及叶参数累加路线保留。它不是完整多线程 Torch engine 的复刻。
- CE 的 autocast FP32 边界、定序行统计及已核实的目标计算舍入；SiLU 保留既有前向，反向采用已验证的 FP32 opmath 求值顺序，并保持高阶图。
- RMS 的限定 CUDA BF16 训练/推理定序统计、直接 rsqrt 及平方/缩放伴随舍入边界；不把该结论扩展到所有 dtype、布局或 legacy 后端。
- CUDA 融合标量按真实 allocator 物化：设备 allocator 在同流单线程初始化，真实 CPU 标量保留合法 host memcpy；无 storage 的内部标量删除写回，并删除消费者内重复 store，避免空指针写及多线程竞争。受影响融合使用新的缓存 key。
- FlashAttention 扩展桥接的 CUDA BF16 GQA 定序 `sum_out`，以及实际输入、生命周期和扩展资源绑定。

这些组件的完整组合由上述训练轨迹验收；历史专项只能在其精确适用范围复用。已有 `JT_LT_CHOICE` stderr 诊断来自历史已提交代码，本次保留，未为文档发布清理而改变已通过快照。

## 发布结构首错与复验范围

发布结构检查曾有 8 项失败，按实际首错修复：梯度覆盖清单补入 11 个已有实现及其真实 CUDA 参照测试；隔离部署探针统一使用 child-process interpreter/environment helper，保留 `-I -S` 与只发现、不导入框架的原断言；重复测试工具提取为共享 helper；SiLU 去除后端入口的 eager 注册，在 BF16 调用内 lazy 导入同一实现，并将同一个 training guard 移出窄分支；nox 镜像 fixture 与当前环境契约对齐。scanner、公式、梯度、原测试断言和数值阈值均未放宽。

相对历史 60 文件包，source702 的 65 文件包的实际运行代码差异仅为 SiLU 初始化时机及等价分支组织；所有后端 CUDA/C++ 公式与梯度源码保持原样。共享 helper 影响的 15 个测试函数按全参数复验，另跑完整 SiLU 训练与模块路由。由于初始化和分支仍属于发布源码变化，两项完整候选 L2 也重新验收，原生参考保持不变。结构修复不能代替完整 CPU 发布门禁的终态。

## 原例、精度与发布边界

匹配轨迹保留原模型、BF16 dtype、两步配置、reentrant checkpoint、实际 batch 与 dropout mask、原断言和适用容差：FP32 为 `rtol=1.3e-6, atol=1e-5`，BF16 为 `rtol=.016, atol=1e-5`。候选和原生参照关闭 TF32，BF16 GEMM 使用完整 FP32 归约，所选严格 Lt 路线不使用 split-K。载荷匹配用于跨框架数值比较，不将诊断的提前停止、缩小输入或额外观察当成官方通过。

optimizer 的 `step` 存在明确类型差异：原生为零维 CUDA FP32 Tensor，候选为 Python float。本次仅按有限且精确的整数计数 `1→2` 验收该字段，不宣称两侧 state API 类型相同。moment 等其余状态的类型、形状、设备及原数值容差检查不变，未知字段拒绝，不能套用 step 的表示例外。

复查时应从上述两个上游 node ID 和同一冻结组合重建完整两步轨迹，核对初始参数/buffers、batch、mask、forward、梯度、实际 optimizer 输入、状态与更新，以及 SFT 的全部推理。只运行裸 node 或某一 VJP 不足以重现此 L2 结论。

该范围没有明确 L4 性能要求，耗时只服务调度，不作吞吐或加速声明。旧 CPU 作业 258448 的 core 记录为 328 passed、45 skipped、1 xfailed，但整体达到时限，只保留历史记录。skip/xfail 不计通过。

## CPU 执行事实与限定发布资格

当前 source0be（66 文件）的合格阶段如下，均在 CPU 上执行，实际 Step 分配 0 GPU；站点要求的 Job 1 GPU 不计作 GPU 计算。原断言保留，skip/xfail 不计通过。

| 实际 Step | 范围 | 结果 |
|---|---|---|
| 259526.1 | pure-native core；启动 probe 无 Torch 兼容层及 FSDP eager 加载 | 98 passed、44 skipped、1 xfailed |
| 259591.1 | native 隔离、view owner、storage layout、FSDP、ZeRO、sharded checkpoint 六个原文件 | 159 passed、0 skipped |
| 259591.2 | Torch core | 230 passed、1 skipped |
| 259591.4 | structure | 1743 passed、4 skipped |
| 259591.6 | packaging | sdist/wheel 审计、源码目录外安装的 CPU core selftest 及 core/compat Torch backward 通过 |

259526 的 38 文件归档已逐 SHA 校验，SHA256 为 `4806226f4ec94b660245a810b80d033626a76f20e598f2ab42bbcad58b6ecead`；259591 归档 SHA256 为 `6553fbd14feb9c917c7b8ea0bafeaa06918579763b8025cb854dfd33d8bc3604`。这里只采纳上述实际通过阶段，不能将两批作业整体称为通过。外部 CPU launcher 清除 native 激活环境键及继承的 CUDA strict 设置；移除重复的 pytest-timeout 插件显式注册，保留安装依赖、`--timeout=900` 与原 completion checker。没有通过修改框架或删除已导入模块修复环境问题。

历史 258975 的命令记录保留：core Step 258975.1 为 328 passed（98 native 选择、230 Torch 选择）、45 skipped、1 xfailed；structure Step 258975.3 为 1743 passed、4 skipped；packaging Step 258975.6 退出码 0，安装 selftest 和 core/compat Torch backward 检查完成。40 个文件的归档 SHA256 为 `c90516768adc2501ecd35504731664d571c13190f85a8e26235a3cfc99bec1ec`。但 CPU gate 全局传入的 `JITTOR_TORCH_RUNTIME_ROOT` 激活了 native 选择的 Torch 环境，故不能将该 native 选择或相关“原生”安装检查作为 pure-native 通过证明；命令成功不消除模式边界。source702 的 258905 GPU 验收本就在明确的 Torch 兼容配置下，不受此次 CPU 模式纠正撤销。

完整 smoke 作业 259068 为 `FAILED 1:0`。首次 native 会话记录 4485 passed、18 failed、87 errors；Torch 会话记录 5259 passed、17 failed、2283 skipped、1 error。正确 native 环境的完整补验 Step 259068.45 被 batch 结束回收，状态 `CANCELLED 0:15`，不能记 complete 或 passed。作业分配 1 GPU，而 CPU smoke Step 分配 0 GPU；缓存恢复不授予验收 credit。

已完成的限定诊断单列：清理 native 激活键后，258975 的相关环境结论不再外推；259068.37 与 .41 各有 2 项原断言通过，Home/worker 用例无需改断言或延长等待。259068.40 在独立 Git17197、pure-native、独占缓存下复现原 concat 失败 `1 != 3`；.44 的默认 native 路线与 Python fallback 均保留已物化 copy 值，无 Torch 导入。这是 [KI-TEST-020](../../agent/manuals/known-issues.md) 登记的原生 CPU 测试／存储契约不一致，位于本组 MS-Swift 103 条清单之外，不是 C 改动引入的失败。

Torch 首错按证据分层：3 项缺 pybind11 头文件，4 项在 CPU gate 中硬编码 CUDA 且未 guard（含尚未进入扩展返回逻辑的 Parameter 用例）；autocast linear 已输出 FP16，失败为 dtype 字符串前缀；sqrt 的 dtype 已通过，硬编码参考与正确 FP32 舍入相差 1 ULP。BF16 tuple getter、to_empty 保值断言与已有实现契约不符，源码未改。alias/structure 的暖进程模块图失败吻合已有 KI-COMPAT-026；bootstrap 与 vLLM teardown 尚需隔离状态证据。源码未改或已有问题线索不等于每项都已经完成旧基线实跑，不能将这 17 项失败和 1 项 error 全部口头判为已证 baseline。

额外 host C++ Step 259591.7 的两个原 CPU 方法均失败、0 skip：在有意禁用 CUDA 的构建中，扩展桥接先要求 CUDA architecture，错误发生于 client 编译之前。原始失败完整保留，不计通过，也不改成跳过。已准备的精确 pybind11 3.0.1 头文件资产不能消除这个架构前置限制。

255417.3 的单卡 CUDA ABI 14/14（其中 dispatch 7/7、fallback 0）按相关未变函数及相同 header `3eebca4e…` 复用。其 C++ 文件为 `4bca35a9…`，当前为 `b7b848e9…`；精确差异仅新增 CUDAGuard include 与限定 BF16 `sum_out` 分支，原 dispatch/Parameter 转换代码未改。新增分支另由真实 GPU 训练覆盖。该旧 Step 不是当前完整 `b7` 文件的实跑，不能据此宣称当前全 C++ 测试重跑通过。

## 当前 66 文件候选与发布状态

`0be95b8f…` 相对 GPU source702 的运行时差异仅为 checkpoint/loss 三处 `amp_reg=0` 改用已有 `jt.amp_flags.disabled=0`。将该既有常量归零后，其余 AST 完全一致，公式与 `auto_mixed_precision_level=0` 保留，原 scanner 通过。另将 TestFindBlas 的非 BLAS fixture 改为临时受控 CPU DSO，原三条拒绝断言的字节与 AST 不变；Linux 真实编译／加载证明保留。所有 CUDA/C++ 源码与 GPU source702 一致。这是显式等价性与 fixture 边界，不是新的 GPU 执行。

四个 core/compat sdist/wheel 已从独立的 66 文件源码构建并严格审计通过；运行时文件逐字节对照，core wheel 仍为 9 added / 6 removed / 47 content，47 项仅 checkpoint/loss 两个哈希变化，派生 RECORD 逐成员核验。构建／归档审计与上述 259591.6 的源码目录外安装验收分别记录。

必要的 CPU 资格阶段现已取得上述真实通过结果；额外 host C++ 失败与全库 smoke 红／取消不被覆盖。C 责任保持 103 条追踪、35 项适用 GPU：复用 33 项精确适用的既有 CUDA 证据，新增两项完整 L2 为 258905.3–4。该 GPU 执行仍绑定 source702；对 source0be 的适用性通过上述等价表达式、未变 CUDA/C++ 源码与 CPU fixture 审计说明，不冒充新包 GPU 复测。当前具备 C 限定范围发布资格，最终真实提交绑定、正常发布与 main 回读仍待完成，整个目标尚未结项。

不补测 CPU-only 官方模型，不扩大为整个 Jittor 的验收。已检查的本地规则没有“任何既有无关 CPU smoke 失败均禁止发布 C 限定结果”的一概门槛；保留 KI-TEST-020、其余 smoke 失败及 host C++ 架构限制，不声称 smoke 全绿、默认安装已全面认证或无条件整包发布。本轮不涉及标签或 PyPI 发包。
