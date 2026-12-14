# macOS ARM64 的原生整数绑定与 NumPy stride 修复

- 状态：限定 CPU 构建及定向回归通过；完整结构门禁未通过
- 日期：2026-12-14
- 基线：`c9f110a6e9b49687568ae68274e955a14ce1a5a3`，提交前与远端 PR #9 head 核对一致
- Owner：Jittor 核心维护者
- 复查条件：Darwin 整数别名、NumPy C API、Python 绑定或 JIT key 格式化变化时

Darwin 的 `long` 与项目 `int64` 的 `long long` 是不同 C++ 类型。原 core 构建先在
`py_converter.h` 失败：NumPy stride 参数要求 `npy_intp*`，实际临时向量是 `int64_t`；
原生 `long` flag 容器也没有显式 Python 转换。解除这两处类型冲突后，下一处首错是
`JitKey << parameters.size()` 的 `unsigned long` 重载歧义。

修复使用 NumPy 自身的 `npy_intp` 保存 byte strides，在 Apple 平台为 `long` 增加
Python Long API 转换，并把 `long`、`unsigned long` 的 JIT key 格式化转发到既有
`int64`、`uint64` 路径。没有修改优化器计算、归约算法、GPU 数学或验收容差。

Apple ARM64、Python 3.11.18、NumPy 1.26.4、Apple clang 21、独立 libomp 环境下：

| 范围 | 实测 |
|---|---|
| 原 core 冷编 | 247 个编译单元完成；CPU 数组的 `.numpy()`、`.data` 与转置值正确 |
| 原 storage view 回归 | 6 个 CPU 参数通过；6 个 CUDA 参数因无卡跳过 |
| 原 `JIT_TEST(jit_key)` | 通过；新增负 long、size_t 与超过 32 位的值不截断断言 |
| 公共 Torch shim | 命名空间所有者为 Jittor，实际 CPU tensor 正确，fallback=0 |
| MS-Swift 原例 | `test_custom_dataset` 与 `test_tool_message_join` 各 setup/call/teardown 通过，零跳过、fallback=0 |
| 完整结构门禁 | 1545 通过、16 失败、23 跳过，未通过 |
| core Native CPU | 91 通过、7 失败、44 跳过、1 xfailed；7 个失败均为 Apple clang 拒绝扩展的 `-fopenmp`；Torch core 为225通过／6失败／3跳过；均停在相同 `-fopenmp` 编译错误；合计316通过／13失败／47跳过／1 xfailed，完整 core 未通过 |

两条下游原例使用真实安装的 Swift 4.5.2，532 个文件的 SHA 与固定 ff512877 在执行前后
均相同；复用精确公开数据/processor，不下载模型权重。第一条保留 5749 行及字段顺序断言，
第二条保留两种 agent 模板完整解码字符串断言。只认证这两个 CPU 原例，不外推 CUDA、
训练、数值梯度或性能。

结构失败涉及缺少 `asv`、原有孤立文档和个人路径、macOS 没有 `sched_getaffinity`、
Apple clang 不接受测试子进程的 `-fopenmp`、已有错误分类/环境变量计数，以及独立语法
检查未定义 `_XOPEN_SOURCE`。未重跑未修源码的完整基线套件，不能把全部失败宣称为已动态证明的
基线失败；这些失败均保留，不在本补丁中放宽检查或掩盖。

定向入口（私有 CPU 编译缓存、显式编译器和 libomp 配置）：

```bash
python -m pytest -q tests/core/test_storage_strides.py -k cpu
python -m pytest -q tests/codegen/test_jit_tests.py::TestJitTests::test_jit_key
JITTOR_TORCH_SHIM=1 python -m pytest -q tests/structure
```

原始日志、完整差分和下游原例证据保存在仓外，按运行时基线加补丁 SHA 记录。
本报告不声称 Linux 或其他后端已执行本次新增定向测试。
