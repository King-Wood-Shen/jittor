# Torch arange 默认 dtype：CPU/CUDA 定向回归通过

- Status: Component validated; full-model numerical acceptance remains open
- Date: 2026-12-15
- Baseline commit: `c9f110a6e9b49687568ae68274e955a14ce1a5a3`
- Owner: A group / Torch factory compatibility maintainers
- Review when: constructor dispatch, default dtype, scalar Tensor or native arange changes

原 GPTQ block0 诊断264055.0的索引值为0–29、dtype为int32，观察器要求int64而失败。独立 Native264143.0证实37个浮点边界逐字节相同；这个整数类型缺陷并未被证明是整模型浮点差异的原因，原模型L2继续保留失败。

[PyTorch 2.11契约](https://docs.pytorch.org/docs/2.11/generated/torch.arange.html)：未指定dtype或为None时，任一start/end/step为浮点则使用默认浮点dtype，否则int64。修复仅在公共Torch工厂适配入口推断dtype，再调用既有原生arange；Var仅读取dtype元数据，不增加item/cpu/numpy/sync。显式dtype及原生Jittor默认路径保持原行为。

真实验证：

- Candidate266440.0：1张RTX4090，87项CUDA工厂回归通过，零跳过、零错误、fallback0；独占冷缓存，实际加载core与jit_utils ELF的SHA另有原始记录。原件8文件、118162字节，全部大小/SHA独立核验。
- Native265729.0：真实Torch2.11.0+cu130，1张RTX4090，32项CUDA默认dtype/值合约通过，未导入Jittor。
- Mac ARM64：相同三份Python源码，基线额外包含Mac ABI修复；工厂88项、相邻dtype31项全过，1项重合，共118独立测试。原生Jittor arange为int32、公共Torch arange为int64，值一致、fallback0。不能把此Mac结果冒充未加ABI修复的基线。
- 旧265697.0因运行器Pytest hook参数名错误，在收集前失败，执行0项，不计通过；仅修运行器后补CUDA，保留旧失败。

CUDA结果SHA256：`dee4bcf56bf37e98a9b4e50a9113f19e9f6952f1c8416f960aa085bfb4630513`。原始日志、SHA清单和可复现运行器保留在独立实验状态区，未版本化；无模型下载或checkpoint，本项耗时不授L4。

发布边界：CPU/CUDA定向组件已验；结构门禁的基线与平台问题单独记录，未宣称整仓全绿。原GPTQ官方模型L2/L4仍未通过，不支持把组件回归替代整模型验收。大整数及负步长原生算术不作新增修复声明；其他设备尚未验证。

源码结构门禁实测1545通过、16失败、23跳过；将相同16个失败节点在同一Mac环境、撤回三份补丁的原基线6bdefc37上复核，16项全部重现，随后三文件逐字节恢复。没有仅Candidate出现的结构失败，但整体门禁仍未通过。失败包括既有文档孤页、私有路径、环境变量登记、平台affinity/OpenMP、缺失asv与头文件编译边界；不在本修复中批量修改它们。布局与中英文文档治理检查通过。
