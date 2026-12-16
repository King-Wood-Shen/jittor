# NoInit、CPU MT 与 CUDA dropout 的有限组件验收

- 状态：限定组件已验收；CPU 发布资格由原宽门禁及精确定向补缺组合，保留两轮原 smoke FAILED，没有单次整套全绿声明。
- 日期：2026-12-16；维护者：核心与兼容层维护者。
- 发布基线：`0d92c923943ac3887c3dc9ccfe2ee5133bb3eb5d`；实验来源：v5 tree `d95ca7246cd7a9784859b3102c2640ae49446882`（base `9896a644`）。移植保留后续 FA2 修复。原实验 tree 不是可安装 commit，也不认证默认下游依赖安装。
- 复查条件：构造器初始化钩子、CPU engine/state 编码、dropout owner/Philox span、缩放或设备派发改变。

## 契约

Torch 构造器通过公开 nn.init 钩子初始化，尊重 HF no_init_weights 与 Accelerate 构造期协议。nn.init 是安装所有者自己的可替换 module，修改它不改写 Native jittor.init。NoInit 不等于完整 meta 算子或任意模型加载支持。

核心增加可选 CPU MT19937 engine 和显式 Fisher-Yates randperm；Torch CPU generator/默认 CPU randperm 选择此路径。Native Jittor 默认 engine 与默认 argsort randperm 保留。状态恢复校验、连续混合抽样由定向测试约束；不宣称 CUDA randperm 全面逐位兼容 PyTorch。

Torch dropout 对连续 FP32 CUDA 输入选择共享 owner 的 Philox keep-mask，按调用顺序预留 span，并采用 FP32 reciprocal-multiply 缩放；保留梯度及显式 state/replay 语义。其他 dtype/layout 与 CPU 路径保留原实现，不授 PyTorch 逐位一致保证；Native jittor.nn.dropout 不替换。无训练、p=0、空输入等边界保留；inplace=True 明确未实现。

## GPU 组件与原模型前缀

`269209.0`：1 张 RTX 4090，正常真实 CUDA build/current 准入；公开 CUDA dropout 32 passed、0 skipped。原 FP32 激活 `[1,140,896]` 的 125,440 值，在 frozen-input、gradient-input、no-grad-context 三条件均逐位匹配独立 Native 参考，并验证梯度、RNG span/replay、真实设备与无 NativeTorch 计算。实际 core SHA256 `33770b70d1b3524fd0e76c5f678bfb03c3e5be0365ecf52e28e478aacf656a38`；四份仓外归档校验通过。只验组件和原激活，不是整模型训练/导出验收。

较早 `268269.0` 的 NoInit 336 个张量、4,399,104 个 FP32 值逐位匹配原参考，只按对应构造器源码和输入复用。

`269539.0` 的 Candidate3 原 SFT 到首次 q_proj LoRA dropout，1 张 RTX 4090，保留原配置与 Trainer 参数，双侧各自控制通过。dropout input/output、attention_mask、input_ids、labels、num_items_in_batch、CPU sampler permutation 共七数组逐位一致，dropout 两端各 125,440 值；仅 CPU sampler 的设备序号存在 None/-1 编码差异。复用 Native `268875.0`，未重跑 Native。实际 core SHA256 `346f1aae7fbf83f7f85f4594eb2091fcc6407b6aa12d7ea9791e92356fe43b04`，四份归档校验通过；服务器独立审计 SHA256 `e1b97ba32f04e210116edf0b8e227266dd82453094311e7da134d3098d28bee4`。optimizer updates=0，严格只接受训练前缀，不授完整 L2、训练 L3、性能 L4 或完整官方 node 信用。[下游 PR52](https://github.com/JittorEcosystem/jittor-ms-swift/pull/52) 已在 main `95c375dcb1446842978e0222caa0b8b59709e2d4` 登记该有限证据，不等于发布实验核心或修改默认依赖 pin。

## CPU 发布资格及失败保全

正常 Native/Torch CPU bootstrap、fresh current 与模式身份均通过。无 cmake 时按 stock 路径保留可选 oneDNN 不可用状态，不下载或禁用库；整个结构门禁没有整体 NoBuild 跳过。

| 范围 | 实际结果 |
| --- | --- |
| Native CPU MT | 40 passed、0 skipped |
| Torch generator/state | 30 passed、27 skipped |
| 真实 HF 4.56.2/Accelerate 1.16 NoInit + CPU dropout | 27 passed、0 skipped（16+11） |
| layout 与完整两根 structure | layout 通过；1731 passed、6 skipped |
| 标准双模式 core | Native 98P/44skip/1xf；Torch 230P/1skip |

Native smoke 原结果为 **1F、4631P、2783skip、332deselected、5xf**：新增 cpu_randperm 尚未登记矩阵 probe。补充真实 CPU MT 探测，用已有独立 Native 固定参考核对 seed42/n19 的两次排列、dtype、状态推进与恢复，且不消耗默认 owner。新增参数节点与原失败节点实际 2P0skip；随后 declaration/deadweight 两节点 2P0skip（含一个重叠节点），原断言、REQUIRE_EXECUTION=1 均保留。原整套 FAILED 与完成标记不改写，已过数学按运行时不变的范围复用。

CUDA-only curand_dropout_keep 的 Philox reservation、launch alignment 和 owner state 没有同协议声明 CPU owner；通用跨 backend 单值 oracle 不适用，矩阵明确登记原因，未加载库按 curand 前缀归属。**通用 CUDA 数值矩阵未跑**；上述 CUDA 32 项、原激活及梯度/counter 验收仍是单独范围。

Torch smoke 原结果为 **21F、5392P、2428skip、1593deselected**。21F 均在 host fixture 的 AST 提取旧私有 _GuardedInit 时 setup 失败，case body 尚未执行。同一运行时的源 fixture 控制为 base0d92 21P、候选旧 fixture 21 个同因 setup error。仅改 fixture 使用当前公开可替换 nn.init module，原 HF 源 SHA、descriptor/context、异常恢复、错误版本及全部测试方法/断言 AST 保持，adapter 生产源码不动；原 21 节点实际 21P0skip，collected=executed=21、exit=0。原整套 FAILED 保留，5392 已过按范围复用。**fake host fixture 不授 Tensor/device 信用**；真实初始化证据另由上表 NoInit27 与 CUDA336 约束。

仓外胶囊曾虽有 2 个数学断言通过，但因文件不在仓库 execution-scope 内退出 1；该尝试保留为失败，不计验收。合格补测使用完整真实 Git 测试树与项目支持的 second-copy 路径：显式 JITTOR_SOURCE_ROOT 指向 genuine a38d 运行时，测试 helper/fixture 来自完整派生 checkout；运行时各源码域与 a38d 全部逐字节一致，正常 NoBuild=0。只有测试元数据、fixture 和成对报告新增，不更改 GPU 已验收数学或新造 ABI。

旧 v5 结构 1730P/1F/6skip 与其 MANIFEST 单项补测等历史失败同样保留。正常四包构建、实际当前 base 成员比较、精确文件和仓外原件 SHA 汇总至 PR。CPU skip 不等于 CUDA/ROCm/NPU 通过；本发布准备不新增 GPU 实验、完整 Swift node、模型 L2、训练 L3 或性能 L4。复查命令保持原选择和断言：

```bash
python tools/run_test_suite.py --tier core --backend cpu
python tools/run_test_suite.py --tier smoke --backend cpu
bash tools/check_repo_layout.sh
JITTOR_TORCH_SHIM=1 PYTHONPATH=python python -m pytest -q tests/structure compat/tests/structure
```
