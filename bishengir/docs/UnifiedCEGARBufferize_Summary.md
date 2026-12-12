# Unified CEGAR-Bufferize 工作总结：我们在做什么、为什么做、做到哪一步

> **一句话概括**：我们在开源 **AscendNPU-IR（BiShengIR）** 编译器中，以**零侵入 LLVM/MLIR 19 上游源码**的方式，设计并实现了一套统一的精确 Bufferization 引擎 **`-unified-cegar-bufferize`**，用来替代上游原本脆弱的 **15-Pass 语法补丁链**；在昇腾全系芯片（910B / 910_93 / 950 / 960 / 310B）上系统性地解决**冗余 `alloc`/`copy` 消除、跨函数（VF）动/静态 `strided` 布局推导、片上 UB 容量硬约束与数值正确性保护**四大核心难题。

---

## 1. 背景与痛点：为什么必须做这件事？

### 1.1 问题根源：GPU Triton 能绕开，但昇腾 NPU 必须正面硬解
- **GPU Triton（SIMT 模型）**中，普通 SSA `tensor` 直接按值降级到线程寄存器结构体，不需要跑 MLIR `One-Shot Bufferize`；只有在必须落入 Shared Memory / TMEM 时才显式生成 `!ttg.memdesc` + `ttg.local_alloc`，且跨函数大多内联、不解通用动态 `strided` 布局。
- **昇腾 NPU（显式片上 UB 内存模型）**中，Vector / Cube 核没有海量每线程寄存器来常驻整块 tile，绝大多数 `tensor` 必须通过 **Bufferization（缓冲化）** 落到有限的片上 **UB**（910B/910_93 仅 **192 KiB**、950 可用 **248 KiB**、950 MIX/SIMT 仅 **216 KiB**、310B **256 KiB**、960 **312 KiB**）。
- 每多出 1 个冗余 `memref.alloc` 就挤占宝贵的 UB，轻则破坏双缓冲（Multi-Buffer），重则导致下游 `PlanMemory` OOM；每多出 1 次冗余 `memref.copy`（`hivm.hir.copy`）就平白增加片上搬运与同步屏障；跨 VF 函数边界推导不出精确 `strided` 布局则会触发重排拷贝或丢失内轴连续性（`stride = 1`）。

### 1.2 MLIR 原生 One-Shot Bufferize 的三大结构性盲区 & 上游 15-Pass 补丁链的困境
当前上游 `AscendNPU-IR` 在 `HIVMBufferizationPipeline.cpp` 中靠堆叠 **15 个串行预处理/后处理补丁 Pass**（`FoldSliceIntoScfFor`、`NormalizeToTensorOp`、两轮 `TensorCopyInsertion`、`InlineFuncToScope` + `OutlineScope` 等）去绕开原生 One-Shot Bufferize 的三大盲区：

| 原生盲区 | 公开 Issue / 典型痛点 | 上游补丁链的局限 |
|---|---|---|
| **盲区 1：全张量别名粒度 + 函数黑盒** | **#518**：逐行/分块不重叠切片循环、跨 VF 调用被误判为 RaW 冲突，疯狂插冗余 `alloc + copy` | `FoldSliceIntoScfFor` 仅做语法级搬移，无法跨函数，遇到复杂嵌套失效 |
| **盲区 2：无向并查集 + 顺序贪心 + 硬件 UB 失明** | **`FlipIf`**：`arith.select`/`scf.if` 兄弟分支互相污染；**`EmptyTensorElimination`**：不感知 UB 上限盲目短接可能撑爆 UB | 必须靠 `CSE` + `CloneTensorEmpty` + 双轮贪心拷贝来回打补丁，顺序极度敏感 |
| **盲区 3：函数边界布局僵化 + `memref` 写副作用失明** | **#475**：跨 VF 动/静态 `strided` 布局推导失败；**#549**：看不见 `to_tensor` 底层 `memref` 写 | `Inline/Outline` 往返脆弱且仍残留自拷贝；`-normalize-to-tensor` 既多插 alloc 又在循环块参数上 `SIGABRT` 崩溃 |

---

## 2. 我们在做什么：Unified CEGAR-Bufferize 统一方案

我们将原本割裂的 15 个 Pass 收敛为**单一模块级 Pass（`-unified-cegar-bufferize`）**，通过三大核心模块协同工作，且**零改动 `third-party/llvm-project` 源码**：

```text
输入 Tensor / 混合 ModuleOp
  │
  ├─► [1] CEGARBufferizeSolver (单调 CEGAR 最小割 + 有向别名图 + UB 容量割)
  │     • 死纯张量写清理（递归副作用校验，不误删带 memref.store 的区域算子）
  │     • to_tensor 底层 memref 写追踪与 memspace 隔离 (#549) + 混合 hivm.hir.v* 只读输入规范化
  │     • 有向转发/别名图（arith.select 有向边根治兄弟污染；PlanMemory 与 custom/custom_macro inplace_outs 契约边）
  │     • CEGAR 懒约束迭代 + 分支定界/贪心最小权重命中集（按 bytes * 10^loopDepth 把拷贝推向循环外）
  │     • 只读根（非 writable to_tensor / writable=false 参数 / 常量张量）保护 + func.return 旧值保护
  │     • 结合 SC 2022 安全门控与按芯片自动推导 UB 预算的数组短接（Array Short-Circuiting）
  │     • 零拷贝物化（未初始化源与只写 DPS outs 生成 copy=false 分配）
  │
  ├─► [2] SliceConflictOracle (三层 Soundness-First 切片 RaW 验证器)
  │     • Tier 0：互斥 scf.if 控制流裁剪、静态盒区间不相交、非环 CFG 支配顺序
  │     • Tier 1：循环归纳变量仿射线性分离、外层迭代空间分离、跨函数参数对几何验证 (#518)
  │     • Tier 2：MLIR 原生 Presburger IntegerPolyhedron 精确整数可行性证明
  │     • CFG 环（cf.cond_br 回边）与未知非线性模式一律保守返回 UnknownFallback，保证零静默精度错
  │
  ├─► [3] InterproceduralLayoutInference + FuncOpInterfaceOverwriter (#475)
  │     • 调用图 DAG 拓扑固定点推导 StridedLayoutSpec 格（支持 extract_slice/expand/collapse/for/if/select）
  │     • 硬件不变量门控（stride=1 / 静态偏移退化检测）驱动有界选择性克隆 (@fn_layout_N)
  │     • 严格保留外部声明函数与显式 bufferization.buffer_layout 的既有 ABI
  │     • 通过临时属性 bishengir.buffer_layout 绕过 LLVM 19 bufferization.layout 限制并在转换末尾清零
  │
  └─► [4] 多出口规范化 + mlir::bufferization::bufferizeModuleOp + 等价视图自拷贝清理
```

### 与学术界最相关工作（Munksgaard et al., SC 2022, Futhark）的定位对比
- **同源思想**：与 Futhark 的 *Array Short-Circuiting* 一致，均在纯值语义数组 IR 上用通用安全分析替代脆弱的局部语法重写（Futhark 用它删掉了 `InPlaceLowering`，我们用它替代了 15-Pass 补丁链），并补齐了论文重点防范的 stencil / 中间读反依赖安全门控。
- **面向昇腾 NPU 的增量创新**：① 将 **NPU 片上 UB 容量硬约束**嵌入短接与求解决策（并按芯片自动适配 192 / 216 / 248 / 256 / 280 / 312 KiB）；② 将短接、分支选择、只读根保护、`to_tensor` 桥接与循环拷贝最小化统一进**全局加权最小割（CEGAR）**；③ 扩展到**跨 VF 函数边界 `StridedLayout` 格推导 + 选择性克隆**。

---

## 3. 已完成的工作与核心进展

### 3.1 核心功能与全管线接入
1. **单 Pass 实现与测试**：完成 `CEGARBufferizeSolver`、`SliceConflictOracle`、`InterproceduralLayoutInference`、`FuncOpInterfaceOverwriter` 与 `UnifiedCEGARBufferize` 驱动。
2. **全 4 条 HIVM 管线接入**（默认关闭，通过 `--enable-unified-cegar-bufferize` 或 `enable-unified-cegar-bufferize=true` 启用）：
   - `--hivm-bufferization-pipeline`
   - `--optimize-hivm-pipeline`（910B / 910_93 membase）
   - `--lower-hivm-pipeline`（950 RegBase V1）
   - `--hivm-v2-pipeline`（950 / 960 RegBase V2）
   - `bishengir-compile --enable-unified-cegar-bufferize`（V1 与 V2 均已接通）
3. **跨芯片 UB 预算自动适配**：`ub-budget-bytes` 默认值升级为 `-1`（自动解析：显式非负值 > 模块附加 HACC spec > 模块 `hacc.target` > 管线 `fallback-target` > 248 KiB 兜底），并对 RegBase MIX/SIMT 函数自动扣除 `MINIMAL_D_CACHE_SIZE`，避免 910B（192 KiB）或 950 MIX（216 KiB）上因按 248 KiB 估算而过度短接。
4. **7 项高危安全/边界漏洞收口**（全卡通用）：
   1. 修复 `func.return` 同时返回旧值与原地更新值时静默覆盖的问题；
   2. 修复非 `writable` 的 `bufferization.to_tensor`、`writable=false` 参数及常量张量被原地覆写的问题；
   3. 修复短接动态切片偏移/尺寸/步长不支配 `tensor.empty` 导致的 MLIR 支配错误；
   4. 修复死写清理误删区域内含 `memref.store` 等副作用算子（及 `custom_macro`）的问题；
   5. 修复 `cf.cond_br` 非结构化 CFG 回边循环在 Oracle 与求解器中被误放行的问题；
   6. 修复布局推导覆盖外部声明函数显式 `bufferization.buffer_layout` ABI 的问题；
   7. 补齐 SC 2022 短接反依赖/中间读/重叠短接安全门控，并统一 `hivm.hir.custom` 与 `hivm.hir.custom_macro` 的精确 `inplace_outs` 契约。

---

## 4. 量化验证结果（最新实测）

| 验证维度 | 覆盖范围 | 实测结果 |
|---|---|---|
| **核心 Lit 回归** | `bishengir/test/Dialect/Bufferization/`（10 套件）+ `hivm-unified-cegar-bufferization-pipeline.mlir` + `Arith/BufferizeSelect.mlir` | **12/12 PASS（100%）** |
| **CEGAR 端到端单测** | `unified-cegar-bufferize.mlir`（Block 0–23，覆盖 #475 / #518 / #549 / FlipIf / UB 割 / 预取 / 跨 VF / 全部 7 项安全守卫与 SC 2022 反例） | **24/24 Block PASS**（`DEFAULT` 与 `TIGHT 512B` 双通过） |
| **Custom Op 原地契约** | `custom-op-bufferize-inplace.mlir` 全量跑 `-unified-cegar-bufferize` | **全部 Block PASS**（`custom_macro` 达 `0 alloc / 0 copy`） |
| **ARM64 原生 CPU 差分执行** | 20 组对抗性算子 × 2 预算 = **40 个原生可执行二进制**，逐元素对拍数学真值与 `copy-before-write` 金标准 | **20/20 PASS**（最大浮点误差 `7.7e-6`，**0 静默精度错**） |
| **全仓 2,666 真实模块压测** | 对比上游 Master 15-Pass 管线 vs `-unified-cegar-bufferize` | **Master 通过而 CEGAR 失败 = 0**；公共通过 **2,498** 个，CEGAR 独有通过 **+41** 个；**CEGAR 独有崩溃 = 0**；公共模块 **`memref.copy`: `923 → 650`（`-273`, `-29.6%`）**、**`memref.alloc`: `5,529 → 5,516`（`-13`）**、总编译耗时 **`59.15s → 58.73s`** |
| **代码规范检查** | `clang-format --dry-run --Werror -style=file` + `git diff --check` | **100% PASS** |

*(注：2,666 模块压测中唯一出现的 1 处 abort 为上游已有共享缺陷 `tile-and-bind-sub-block.mlir#55`，根因在未改动的 `HIVM/Transforms/BufferizableOpInterfaceImpl.cpp:86`，Master 与 CEGAR 均触发。)*

---

## 5. 代码现在在什么地方？（代码地图）

### 5.1 本地仓库与分支状态
- **本地工作目录**：`/Users/guoning.huang/code/AscendNPU-IR`
- **工作分支**：`feat/unified-cegar-bufferize`（基于上游 `master` `0803b0e`）
- **注意**：`third-party/llvm-project` 为本地同步的 LLVM 19.1.7 + Ascend 补丁目录（未跟踪），**零源码改动，切勿纳入提交**。

### 5.2 核心新增与改动文件清单

| 模块 | 文件路径（相对仓库根） | 职责 |
|---|---|---|
| **CEGAR 求解器** | `bishengir/include/bishengir/Dialect/Bufferization/Transforms/CEGARBufferizeSolver.h`<br>`bishengir/lib/Dialect/Bufferization/Transforms/CEGARBufferizeSolver.cpp` | `to_tensor` 桥接、混合输入规范化、有向别名图、CEGAR 最小割、只读根与安全短接、UB 容量割与零拷贝物化 |
| **切片冲突 Oracle** | `bishengir/include/bishengir/Dialect/Bufferization/Transforms/SliceConflictOracle.h`<br>`bishengir/lib/Dialect/Bufferization/Transforms/SliceConflictOracle.cpp` | 三层 Soundness-First 切片/跨函数 RaW 验证器（含 Presburger 与 CFG 环检测） |
| **跨函数 Layout 推导** | `bishengir/include/bishengir/Dialect/Bufferization/Transforms/InterproceduralLayoutInference.h`<br>`bishengir/lib/Dialect/Bufferization/Transforms/InterproceduralLayoutInference.cpp`<br>`bishengir/lib/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.cpp` | DAG 固定点 `StridedLayoutSpec` 推导、选择性克隆、外部 ABI 保护与 `bishengir.buffer_layout` 消费清理 |
| **Pass 驱动与定义** | `bishengir/lib/Dialect/Bufferization/Transforms/UnifiedCEGARBufferize.cpp`<br>`bishengir/include/bishengir/Dialect/Bufferization/Transforms/Passes.h`<br>`bishengir/include/bishengir/Dialect/Bufferization/Transforms/Passes.td`<br>`bishengir/lib/Dialect/Bufferization/Transforms/CMakeLists.txt` | `-unified-cegar-bufferize` 驱动、按芯片自动解析 UB 预算、多出口规范化与自拷贝清理 |
| **HIVM 全管线接入** | `bishengir/include/bishengir/Tools/bishengir-compile/Options.td`<br>`bishengir/include/bishengir/Dialect/HIVM/Pipelines/HIVMBufferizationPipeline.h`<br>`bishengir/lib/Dialect/HIVM/Pipelines/HIVMBufferizationPipeline.cpp`<br>`bishengir/lib/Dialect/HIVM/Pipelines/HIVMPipelines.cpp`<br>`bishengir/include/bishengir/Dialect/HIVM/Pipelines/v2/Passes.h`<br>`bishengir/lib/Dialect/HIVM/Pipelines/v2/HIVMV2Pipelines.cpp`<br>`bishengir/lib/Tools/bishengir-compile/regbase/PassPipelineV2.cpp` | `--enable-unified-cegar-bufferize` 开关与 `target` 透传，接入全部 4 条 HIVM 管线及 `bishengir-compile` |
| **回归测试与文档** | `bishengir/test/Dialect/Bufferization/unified-cegar-bufferize.mlir`<br>`bishengir/test/Dialect/HIVM/hivm-unified-cegar-bufferization-pipeline.mlir`<br>`bishengir/docs/UnifiedCEGARBufferize_Design_And_Handoff.md`<br>`bishengir/docs/UnifiedCEGARBufferize_Summary.md` | 24 组单测、多芯片 UB 与管线端到端测试、详细设计交接文档与本总结文档 |
| **仅 macOS 编译兼容** | `bishengir/lib/Tools/hivmc/BishengLlcBridge.cpp`（提交 `94f3b12`，8 行） | 仅本地 macOS 构建需要，提 Linux/上游 PR 时可直接剥离 |

---

## 6. 下一步计划

1. **P1-1（实机/算子仓验收）**：在昇腾 950（及可选 910B/910_93）实机 + 目标 Triton 算子仓上跑批量对照（Master 15-Pass vs `--enable-unified-cegar-bufferize`），采集编译成功率、UB 峰值、数值精度与端到端 Cycle/带宽收益。
2. **P2-1（泛化演进与上游合入）**：
   - 接入 `ValueBoundsConstraintSet` 实现动态 shape 符号 UB 预算；
   - 按存储层级（GM / L1 / L0 / UB）差异化设置拷贝带宽权重；
   - 扩展递归 SCC 保守动态布局降级与带 permutation map 的 `vector.transfer` 精确仿射分析；
   - 按仓库 `AGENTS.md` 提交规范整理纯 Linux PR 分支（剥离 `94f3b12`）并在 Linux CI 上运行全量 `check-bishengir`。
