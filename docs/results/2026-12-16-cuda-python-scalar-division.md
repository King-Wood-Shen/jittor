# CUDA Python 标量除法：倒数乘的舍入与常量梯度

- 状态：限定组件 CUDA 验证通过；发布前 CPU core/smoke 与最终结构门禁另行记录。
- 日期：2026-12-16
- 基线：`e4217614af297cb75700ba333d64e9bed0d8eaad`；验证代码树 `01747f03583e6fb480873bdde267a58879c3de4c`。
- 维护者：Jittor 核心维护者
- 复查条件：Torch 标量除法、dtype 提升、设备派发或常量自动微分策略变化。

## 根因与修复契约

真实 Torch 2.13.0+cu130 的 CUDA Python 标量除数路径先以高精度计算倒数，再转换到 opmath dtype 后相乘。直接除法在 FP32/FP64 舍入边界可以相差一个词；原 Phi3Su RoPE 的频率计算实际暴露了该差异。历史 [Python 浮点除法报告](2026-11-01-python-float-division.md) 使用不同 Torch 版本；其旧 CUDA 结论不能替代本次 2.13 的实际位模式。

修复归属 `jittor.compat.torch`：Python `value / scalar`、`torch.div` 和 Python fallback 共用同一选择函数。仅 CUDA 上浮点 Tensor 除有限、非零的 Python int/float 使用新路径；float16/BF16 在 FP32 做 opmath，FP64 保留 FP64，最后恢复输出 dtype。倒数是停止梯度的常量，numerator 的梯度保持 leaf 精度；不需要梯度的输入不产生可导常量路径。

Tensor 除数（包括 0-D Tensor）、反射除法、rounding_mode、bool/complex/NumPy scalar、非有限值、零及超出 int64 范围的 int 保留原分派。CPU 与 NPU 不选择此 CUDA helper；不把源代码分支审计当作这些设备或 GPU 0-D 除数的实际数值验收。原生 `jt.Var` 的默认计算语义不由本修复改写。

## 实际验证

单张 RTX 4090，数字 Step `268138.0`；正常 CUDA bootstrap 完成，实际 core SHA 以该轮原件记录为准，cuBLAS 实际加载，backend fallback 为0。公开文件 `compat/tests/torch/test_cuda_python_scalar_division.py` 两项完整执行，**2通过、0跳过**：

- FP32/FP64 的六个固定 numerator，Python int/float 的96、3及pi，operator、torch.div与Python fallback 对真实 Native 位模式逐位一致。
- FP32/FP64/FP16/BF16 的常量停止梯度、输出与leaf梯度精度/设备，以及解析 `1/scalar` 梯度逐位一致。

同一公开修复还执行原 Phi3Su 类，原输入 `[1,32,1320,96]`、position `[1,1320]`，三次 inv_freq/cos/sin 全部与 Native `267348.0` 原件逐位一致，`private_arithmetic_patch=false`。这是组件补充证据，不是整个模型通过。GPU 0-D Tensor 除数仅检查了源分派，未据此新增实测声明。

同三文件源码的已有 CPU promotion/constant-gradient **31项通过**与完整结构 **1588通过、6跳过**按适用范围复用；CPU 不执行新增 CUDA 数学两项。发布树仍需正常 core/smoke 和新增文档/清单的结构检查，具体终态由 PR 验证记录给出。无 cmake 的环境按 stock optional oneDNN 不可用规则运行，不下载依赖、不关闭库来制造通过。

## 复现与边界

使用干净、独占的状态/缓存；先在真实 CUDA 环境正常 bootstrap，再运行：

```bash
JITTOR_TORCH_SHIM=1 JITTOR_TEST_DEVICES=cuda PYTHONPATH=python \
  python -m pytest -q compat/tests/torch/test_cuda_python_scalar_division.py
python tools/run_test_suite.py --tier core --backend cpu
python tools/run_test_suite.py --tier smoke --backend cpu
```

Phi3Su 原完整模型 default 请求尚未验收：该轮在首次 forward 之前因私有 layer metadata 门禁中止，不能记作模型数学失败或通过。官方原 node、完整模型 L2、CPU/NPU 的本 helper 数学覆盖与性能 L4 均不在本报告通过范围。原始 JUnit、Native gold、core身份、物理设备和数组属于 `$JITTOR_LAB_ROOT` 未版本化证据，PR记录其来源与SHA，不把原日志或二进制放入仓库。
