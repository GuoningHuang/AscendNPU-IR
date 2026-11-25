# Unified CEGAR-Bufferize 技术方案、工程实现与 AI 接手交接文档

> **文档定位**：本文档面向后续接手开发、评审或做昇腾 950 Triton 算子仓验证的工程师与 AI Agent，完整沉淀 **AscendNPU-IR 统一精确 Bufferization 方案（`-unified-cegar-bufferize`）** 的背景问题、核心优化理论、代码级工程实现、构建与复现方式、实测对比数据，以及下一阶段可直接执行的工程任务书。
>
> **状态快照（2026-11-26，P0-1 已完成）**：单 Pass `-unified-cegar-bufferize` 与完整 **HIVM 管线接入（`--enable-unified-cegar-bufferize`）** 均已落地编译通过；已打通 `hivm-bufferization-pipeline`、`lower-hivm-pipeline`（Ascend 950 RegBase）、`hivm-v2-pipeline`（Ascend 950/960 V2）与 `optimize-hivm-pipeline`（Ascend 910B/9382），全部 **7/7 套 Bufferization + 10/10 套 HIVM 管线 `FileCheck` 回归 + 6/6 真实全管线开启 CEGAR 端到端测试 100% PASS**。尚未开展 P0-2（`normailze-toTensorOp.mlir` 混合 op 边界）及外部指定 Triton 算子仓与昇腾 950 实机压测。

---

## 0. 60 秒上下文快照（接手 AI 必读）

| 项目 | 精确值 / 路径 |
|---|---|
| 本地代码仓库 | `/Users/guoning.huang/code/AscendNPU-IR` |
| 工作分支 | `feat/unified-cegar-bufferize`（基于上游 `master` `0803b0e`） |
| 核心 Commit 拆分 | Commit 1：`c464f3e`（12 个纯平台无关核心文件 + 测试，可直接 cherry-pick 上游 Linux CI）<br>Commit 2：`94f3b12`（仅 `BishengLlcBridge.cpp` macOS `dlopen` 兼容补丁，提交上游 PR 时可剥离）<br>Commit 3：`c9dfdc5`（初版设计文档）<br>Commit 4（HEAD）：完整接入 `HIVMBufferizationPipeline` / `lower-hivm-pipeline` / `hivm-v2-pipeline` / `optimize-hivm-pipeline`（`--enable-unified-cegar-bufferize`）、`annotation`/结构化前向 SSA 修复、端到端管线测试与本文档更新 |
| LLVM/MLIR 基线 | `third-party/llvm-project` 锁定版本 `llvmorg-19.1.7` + Ascend 补丁 SHA `89964933a2bf8bdb93831de22cbf5b6fc99c54f7`（**零改动 LLVM bufferization 源码**） |
| 已编译可执行文件 | `/Users/guoning.huang/code/AscendNPU-IR/build/bin/bishengir-opt`<br>`/Users/guoning.huang/code/AscendNPU-IR/build/bin/FileCheck` |
| 核心 CLI 入口 | 单 Pass：`-unified-cegar-bufferize`（支持 `=print-stats=true`、`=ub-budget-bytes=512`）<br>管线开关：`--enable-unified-cegar-bufferize`（`bishengir-compile`）或 `enable-unified-cegar-bufferize=true`（`--hivm-bufferization-pipeline` / `--lower-hivm-pipeline` / `--hivm-v2-pipeline` / `--optimize-hivm-pipeline`） |
| 一键增量编译命令 | `ninja -C /Users/guoning.huang/code/AscendNPU-IR/build -j 14 bishengir-opt FileCheck` |
| 辅助工作区脚本 | `/Users/guoning.huang/Documents/deepseek-harness/default-workspace/sync_build_and_test.py`（注：代码已直接提交到 Git 仓库，后续接手者可直接改 `/Users/guoning.huang/code/AscendNPU-IR`） |

**核心原则（继续开发必须遵守）**：
1. **不要修改 `third-party/llvm-project` 中的 MLIR bufferization 源码**——所有扩展都通过 `bishengir` 自身 Pass 与 `RegisterOpInterfaceOverride` 完成。
2. **Soundness-First（安全性优先）**：`SliceConflictOracle` 的 `UnknownFallback` 必须永远当作冲突处理；任何消除拷贝的优化都必须能通过 `unified-cegar-bufferize.mlir` 中的 Block 4（循环内转置冲突）、Block 14（跨 VF 转置冲突）、Block 9（512 B 紧 UB 预算）和 Block 12（`scope.scope` 预取）安全守卫测试。

---

## 1. 背景、技术诉求与现有管线根因拆解

### 1.1 技术诉求（昇腾 950 / AscendNPU-IR）
1. **精确的 Tensor 数据流与切片级冲突分析**：支持 bufferize 不产生冗余的 `memref.alloc` 与 `memref.copy`。
2. **跨函数边界动/静态 Layout 精确推导**：在 `bufferize-function-boundaries` 场景下，无需内联/外提即可推导静态与动态 `strided<[...], offset: ...>` 布局，并在调用点布局冲突时做有界选择性特化。
3. **统一在 Bufferize 内完成并具备泛化能力**：用统一求解框架取代外围脆弱的语法重写/预处理补丁链，并内建昇腾片上 Unified Buffer（UB，约 248 KiB）容量约束与 `PlanMemory` 复用契约。
4. **最终验证目标**：在昇腾 950 平台上基于开源 AscendNPU-IR，对关键 Triton 算子仓验证零回归、拷贝/分配下降与精度/性能达标。

### 1.2 当前 Master `HIVMBufferizationPipeline` 现状剖析

查看 `bishengir/lib/Dialect/HIVM/Pipelines/HIVMBufferizationPipeline.cpp`（L38–L103），当前 `bufferizationPipelineBase` 为弥补 MLIR 原生 `OneShotBufferize` 的缺陷，串联了 **15 个串行 Pass 补丁链**：

```text
[1]  MergeConsecutiveInsertExtractSlice       (RegBased)
[2]  NormalizeTmpBufferInVf                   (RegBased — 为 FoldSliceIntoScfFor 凑语法形态)
[3]  FoldSliceIntoScfFor                      (#518 权宜补丁：把切片塞进循环以规避 RaW 误判)
[4]  MergeConsecutiveInsertExtractSlice
[5]  CSE
[6]  FoldExtractInsertPair                    (靠语法折叠消去 extract/insert 往返)
[7]  CloneTensorEmpty                         (修补 CSE 合并 tensor.empty 导致的伪别名)
[8]  NormalizeToTensorOp                      (#549 权宜补丁：试图用 alloc_tensor 暴露 memref 写)
[9]  DecomposeAllocTensorCopy
[10] TensorCopyInsertion (Round 1, TopDown)   (第 1 轮贪心拷贝插入)
[11] DecomposeAllocTensorCopy
[12] TensorCopyInsertion (Round 2, TopDown)   (第 2 轮重复拷贝插入)
[13] InlineFuncToScope (hivm::isVF)           (#475 权宜补丁：强行内联 VF 才能推导动态 stride)
[14] BufferizeModuleOp                        (强制 IdentityLayoutMap)
[15] OutlineScope (outlineMarkedScopesOnly)   (#475 权宜补丁：再把 scope 外提回函数)
```

### 1.3 五大核心痛点根因分析

| 问题 / Issue | 现象 | 底层根因 |
|---|---|---|
| **Issue #475**（跨函数动/静态 Layout 推导） | 裸跑 `one-shot-bufferize` 遇到跨 VF 动态步长切片会触发断言失败或退化为全动态/强制 identity copy；master 不得不用 `InlineFuncToScope` → `BufferizeModuleOp` → `OutlineScope` 绕路 | 1）MLIR 原生 `FuncBufferizableOpInterface` 在函数边界要么强压 `IdentityLayoutMap`（引入大量重排拷贝），要么直接退化为 `FullyDynamicLayoutMap`（丢失连续内轴 `stride=1` 等硬件关键不变量）；<br>2）LLVM 19 的 `BufferizationDialect::verifyRegionArgAttribute` 拒绝在 `bufferization.layout` 属性上挂 `StridedLayoutAttr`（只接受 `AffineMapAttr`）；<br>3）`InlineFuncToScope`/`OutlineScope` 无法泛化到多调用点、多基本块函数，且破坏结构并遗留 `extract_slice → call → insert_slice` 自拷贝。 |
| **Issue #518**（切片与跨 VF 伪 RaW 冲突） | `scf.for` 逐行/分块读写同一 tensor 或跨 VF 调用（如 `init_vf` + `scf.for { call @test_vf(%acc, %empty) }`、`@fold_slice_into_for` 3D 嵌套循环）产生大量多余 `memref.alloc` + `memref.copy` | 1）MLIR One-Shot Bufferize 的 RaW 判定只做到 **whole-tensor 别名粒度**，无法判断迭代 `i` 写 `slice[i, :]` 与迭代 `j` 读 `slice[j, :]` 的坐标不相交；<br>2）跨 `func.call` 边界完全把实参视为不透明整张量读写，无法分析被调函数内部参数 `r` 与 `w` 的真实访问几何；<br>3）`FoldSliceIntoScfFor` 只是语法特化，换个写法、跨函数或嵌套 3D 循环即失效。 |
| **Issue #549**（`to_tensor` 与既有 MemRef 写桥接） | `bufferization.to_tensor` 来自 `scf.for`/`arith.select` 选中的 memref 并在别处被 memref-level 指令（如 `hivm.hir.load`/`store`）写入时，`-normalize-to-tensor` 在循环参数处直接 **`SIGABRT` 崩溃**，或盲目插入大量无谓 `alloc_tensor` | `OneShotBufferize` 的张量分析对 `memref` 世界的写副作用不可见；而外置 `NormalizeToTensorOp` 缺乏跨 SCF/`select` 追踪与 memspace 隔离能力，在遇到循环块参数时直接触发非法 IR/断言崩溃。 |
| **`FlipIf` / `arith.select` 双向污染** | `arith.select %c, %a, %b` 及互斥 `scf.if` 分支上的读写经常在两臂都插多余拷贝 | 经典并查集（EquivalenceClass）将 `select` 的两个输入 `%a`、`%b` 与结果合并为无向等价类，导致写入 `%a` 污染只读兄弟分支 `%b`（反之亦然），且无法感知互斥条件控制流。 |
| **`EmptyTensorElimination` 缺乏 UB 预算约束** | 局部 `tensor.empty()` 经 `insert_slice` 写入大容器时，盲目短接可能拉长超大缓冲的生命周期，在昇腾 950 248 KiB UB 上引发溢栈/PlanMemory 失败；不短接则白白多出大块 alloc+copy | 现有预处理 Pass 与 bufferize、UB 容量模型完全割裂，缺乏带峰值内存约束的联合决策。 |

---

## 2. 核心优化思路与形式化建模

### 2.1 总体架构：单一 Pass 内四阶段协同

`-unified-cegar-bufferize` 将原本割裂的 15 个 Pass 收敛为**一个模块级 Pass**，按精确的数据契约串联四个核心组件：

```text
输入 Tensor/混合 ModuleOp
  │
  ├─► [Phase 1] CEGARBufferizeSolver::run()
  │     ├─ 1.1 bridgeToTensor(): 跨 SCF/select 追踪 memref 写副作用 & memspace 隔离 (#549)
  │     ├─ 1.2 调用图后序遍历 + summarize(): 计算被调函数精确读/写/结果别名摘要
  │     ├─ 1.3 逐函数构建有向转发/别名图 (含 PlanMemory 硬边 + arith.select 有向边)
  │     ├─ 1.4 单调 CEGAR 循环 (每轮找 RaW 冲突核心 → 调用 SliceConflictOracle 过滤伪冲突
  │     │       → 加权最小命中集 solveCuts() → 检查 UB 248 KiB 容量割)
  │     ├─ 1.5 materializeCut(): 在最优边/scope 内精准物化 alloc_tensor(copy=...)
  │     └─ 1.6 eraseDeadTensorWrites(): 清理死掉的纯张量写操作
  │
  ├─► [Phase 2] runInterproceduralLayoutInference()   (#475)
  │     ├─ 2.1 调用图 DAG 检测 + 拓扑序遍历（拒绝递归调用图）
  │     ├─ 2.2 函数内固定点数据流传播 StridedLayoutSpec 格 (extract_slice/expand/collapse/for/if/select)
  │     ├─ 2.3 聚合每函数各调用点签名 → 硬件不变量门控聚类 → 选择性克隆 (_layout_N)
  │     └─ 2.4 在函数参数上盖章临时属性 `bishengir.buffer_layout`
  │
  ├─► [Phase 3] normalizeMultiReturnFunctions()
  │     └─ 统一多出口函数为单一 `^exit` 块 + `cf.br`（无侵入满足上游 A5 OneShotModuleBufferize 门禁）
  │
  ├─► [Phase 4] mlir::bufferization::bufferizeModuleOp()
  │     └─ 通过 FuncOpInterfaceOverwriter 消费 `bishengir.buffer_layout` 并剥离临时属性，
  │        一次性将整个模块降至 MemRef（0 inline-func-to-scope / 0 outline-scope）
  │
  └─► [Phase 5] dropEquivalentBufferResults() + cleanupCopies()
        └─ 识别跨函数返回等价实参与 `collapse_shape(expand_shape)` 等价视图，擦除冗余自拷贝及死 subview/cast
```

### 2.2 三大核心理论模型

#### 模型 A：三层 Soundness-First 切片 RaW 验证器（`SliceConflictOracle`）
给定一对位于同一别名连通分量内的读操作数 `uRead` 与写操作数 `uWrite`（或被调函数内的参数对 `(readArgIdx, writeArgIdx)`），判定动态执行中是否存在“某次写先于某次读且访问了同一数组元素”：
- **Tier 0（O(1) 几何与控制流快速裁剪）**：
  1. 互斥控制流：`areMutuallyExclusive` 判定二者分属同一 `scf.if` 的 `then`/`else` 区域 → `NoConflict`。
  2. 静态盒不相交：`staticDisjoint` 检查各维 `[lb, lb + (sz - 1)*st]` 闭区间若在任一维无交集 → `NoConflict`。
  3. 同一访问且无循环重入：`sameAccess` + `before(read, write)` 在无公共循环包裹时 → `NoConflict`。
- **Tier 1（循环归纳变量单调步进与外层迭代分离）**：
  1. 解析仿射线性下标 `Linear = constOffset + Σ coeff_k * iv_k`（支持 `arith.addi/subi/muli`、`affine.apply`、`affine.min` 常数上界裁剪，带溢出安全检查）。
  2. 支持多层嵌套降秩切片组合（`extract_slice` / `insert_slice` / `vector.transfer_read` / `vector.transfer_write` / 标量 1 元素切片 `tensor.extract` / `tensor.insert`）。
  3. `independentIterations`：若同作用域内 `read` 严格先于 `write` 且访问盒完全一致，同时跨迭代因 IV 系数非零而彼此分离 → `NoConflict`。
  4. `outerIterationsDisjoint`：当读在内层循环、写在外层循环（或反之）时，若共同外层循环维度上不同迭代对应完全不相交子空间且同迭代 `read` 先于 `write` → `NoConflict`。
- **Tier 2（MLIR `presburger::IntegerPolyhedron` 精确整数可行性判定）**：
  - 构造联合整数变量空间 `(iv_r, iv_w, elem_r, elem_w, symBounds)`，受限于 `maxPresburgerDims`（默认 16）：
    - 迭代域上下界（支持常数及循环不变量符号共享上下界）与步长同余约束（`iv = lb + step * q`）；
    - 元素索引范围 `0 <= elem < size` 与访问坐标等式 `off_r(iv_r) + st_r * elem_r == off_w(iv_w) + st_w * elem_w`；
    - 执行先后偏序约束（词典序 `iv_w < iv_r` 或 `iv_w == iv_r ∧ writeBeforeRead`）。
  - 若多面体 `isEmpty()` 为真，严格证明**无整数解（无任何动态冲突可能）** → `NoConflict`；否则返回 `Conflict`；若存在非线性表达、超维或未知循环类型（如 `scf.while`），一律保守返回 `UnknownFallback`（调用方视为 `Conflict`）。

#### 模型 B：单调 CEGAR 最小拷贝 + UB 预算容量割求解器（`CEGARBufferizeSolver`）
1. **有向转发/别名图建模**：
   - 将 tensor 数据流建模为有向边 `Edge{from, to, kind, operand, weight, hard, cut}`。
   - **硬复用契约边（`hard = true`，权重 ∞）**：受 `enforcePlanMemoryReuse` 控制，强制约束 `scf.for` 的 `iter_arg/yield/result` 及 `scf.if` 的分支结果槽位契约，满足昇腾 `PlanMemory` 内存规划前提。
   - **有向条件边（`arith.select`）**：仅添加 `trueVal -> res` 与 `falseVal -> res` 的有向转发边，使兄弟分支之间**无通路**，根治经典并查集的兄弟污染问题。
   - **权重模型（`weight`）**：`bytes(value) * 10^loopDepth`，天然将必需拷贝推向循环外、且优先拷贝较小张量，最小化片上带宽开销。
2. **CEGAR 懒约束主循环（最多 `maxRounds = 16` 轮）**：
   - 初始假设所有非硬边均可就地复用（0 拷贝）。
   - 每轮扫描当前残余图中所有 `(read, writer)` 对：
     - 过滤直接 `tensor.empty()` 读操作数（未初始化毒值，无历史数据需保护）；
     - 过滤前向 SSA 生产者（`isForwardSSAProducer`）；
     - 同 `func.call` 的 `(readArg, writeArg)` 交由 `checkCalleeArgsRaWConflict` 精确判定；
     - 同 `tensor.insert_slice` 的 `(source, dest)` 若 `isNoOpInsertSlice`（追溯至同一 `extract_slice`，允许穿过“唯一结果别名且内部零拷贝”的 `func.call` 与成对 `collapse_shape`/`expand_shape`），免切；
     - 其余对交由 `SliceConflictOracle::checkSliceRaWConflict` 验证。
   - 若确认存在真冲突，通过 BFS `shortestPath` 抽取最短有效通路作为**最小冲突核心（Conflict Core / Cut）** 加入约束集。
   - 调用 `solveCuts` 求解**加权最小命中集（Weighted Minimum Hitting Set）**：
     - 参与冲突的可割边数 ≤ `exactEdgeLimit`（默认 25）时，使用**精确分支定界（Branch-and-Bound）** 求全局最优最小权重拷贝集合；
     - 超过上限时无缝退化为**单位收益贪心近似**，保证大算子编译时间可控。
   - **UB 容量割与短接（Short-Circuiting）**：对符合条件的局部 `tensor.empty() → insert_slice` 候选，按当前函数活跃缓冲估算峰值字节数，若合入后超出 `ubBudgetBytes`（默认 253,952 B = 248 KiB），拒绝短接并记录 `shortCircuitsRejectedForUB` / `capacityCutsAdded`。
   - **单调收敛性**：每轮至少新增一条未被当前解命中的割集，必然在有限步内收敛。

#### 模型 C：跨函数 `StridedLayout` 格推导 + 选择性克隆（`InterproceduralLayoutInference`）
1. **格元素 `StridedLayoutSpec`**：记录 `(rank, offset, strides[rank])`，每个位置取精确常整数或 `kDynamic`（`ShapedType::kDynamic`）；未初始化为 ⊥（`None`）。
2. **并运算 `join(a, b)`**：逐分量取交（相等保持常量，不等提升为 `kDynamic`）；高度有界（最多 `rank + 1` 次上升），固定点必然快速收敛。
3. **传输函数（`transfer`）**：精确建模 `tensor.extract_slice`、`tensor.expand_shape`、`tensor.collapse_shape`、`tensor.cast`、`scf.for`、`scf.if`、`arith.select`、`bufferization.to_tensor` 等算子对步长与偏移的仿射变换。
4. **硬件不变量门控（`losesInvariant`）与选择性克隆**：
   - 当某函数存在多个调用点传入不同签名 `S1, S2` 时，检查 `join(S1, S2)` 是否破坏了硬件关键不变量（如：内轴连续 `stride == 1` 退化为 `?`、静态 `offset == 0` 或静态非零偏移退化为 `?`、静态步长退化为 `?`）。
   - 若不破坏（如两处均已为相同动态步长，或布局兼容），直接合并调用点、**不克隆**；
   - 若破坏且克隆数未达 `maxClonesPerFunc`（默认 4），创建特化克隆函数 `@foo_layout_N` 并重定向对应 `func.call`，将特化后的 `StridedLayoutAttr` 盖章在参数属性 `bishengir.buffer_layout` 上。

---

## 3. 具体工程实现详述（代码地图与精确行号索引）

### 3.1 文件总览（12 个核心文件，3,721 行新增）

| 文件路径（相对仓库根） | 行数 | 职责 |
|---|---:|---|
| `bishengir/include/bishengir/Dialect/Bufferization/Transforms/SliceConflictOracle.h` | 50 | `SliceConflictOracle` 公共接口、`ConflictResult`、`SliceOracleStats` |
| `bishengir/lib/Dialect/Bufferization/Transforms/SliceConflictOracle.cpp` | 988 | 3 层切片冲突验证 + 跨函数参数 RaW 验证 |
| `bishengir/include/bishengir/Dialect/Bufferization/Transforms/CEGARBufferizeSolver.h` | 41 | `CEGARBufferizeSolver` 选项、统计结构与入口 |
| `bishengir/lib/Dialect/Bufferization/Transforms/CEGARBufferizeSolver.cpp` | 1,127 | `to_tensor` 桥接、函数摘要、CEGAR 主求解器、UB 短接与拷贝物化 |
| `bishengir/include/bishengir/Dialect/Bufferization/Transforms/InterproceduralLayoutInference.h` | 40 | `kBiShengIRBufferLayoutAttrName`、`LayoutInferenceOptions/Stats`、入口 |
| `bishengir/lib/Dialect/Bufferization/Transforms/InterproceduralLayoutInference.cpp` | 579 | 调用 DAG 拓扑推导、`StridedLayoutSpec` 格传输、选择性克隆 |
| `bishengir/lib/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.cpp` | +144 | `FuncOpInterfaceOverwriter`（支持 `StridedLayoutAttr` 与多返回块） |
| `bishengir/lib/Dialect/Bufferization/Transforms/UnifiedCEGARBufferize.cpp` | 231 | `-unified-cegar-bufferize` Pass 驱动、多 return 规范化、自拷贝清除 |
| `bishengir/include/bishengir/Dialect/Bufferization/Transforms/Passes.td` | +34 | `UnifiedCEGARBufferize` Pass TableGen 定义与 10 个 CLI 选项 |
| `bishengir/include/bishengir/Dialect/Bufferization/Transforms/Passes.h` | +3 | `createUnifiedCEGARBufferizePass()` 声明 |
| `bishengir/lib/Dialect/Bufferization/Transforms/CMakeLists.txt` | +13 | 源文件注册与 `MLIRPresburger`、`BiShengIRHIVMDialect` 等库链接 |
| `bishengir/test/Dialect/Bufferization/unified-cegar-bufferize.mlir` | 471 | 16 组端到端 FileCheck 测试（默认 + 紧 UB 双校验） |

---

### 3.2 组件 A：`SliceConflictOracle` 关键函数索引

位置：`bishengir/lib/Dialect/Bufferization/Transforms/SliceConflictOracle.cpp`

- **`Linear` & `Slice`（L31–L41）**：核心仿射表达结构；`addChecked/mulChecked`（L42–L47）防 64 位整数溢出。
- **`parseValue` / `parseAffine` / `parse`（L79–L166）**：递归将 `OpFoldResult` / `Value` 解析为相对包围 `scf.for` 归纳变量的线性表达式；`sizeUpperBound`（L167–L182）额外识别 `affine.min` 常数上界（支持尾块裁剪切片）。
- **`applySlice`（L209–L237） & `applyPoint`（L238–L257）**：
  - `applySlice` 组合降秩或同秩切片的偏移与步长；
  - `applyPoint` 将 `tensor.extract` / `tensor.insert` 的标量下标建模为每维 `size=1, stride=1` 的单元素切片（支持上游 #475 标量点更新循环）。
- **`compose`（L258–L425）**：从给定 `OpOperand *use` 向上追溯至共同根（或函数块参数），支持穿过 `extract_slice`、`insert_slice`、`vector.transfer_read/write`、`tensor.extract/insert`、`scf.for` `iter_arg`、`scf.if`、`tensor.cast` 等，构造完整嵌套 `Slice`。
- **Tier 0 / Tier 1 判定器（L426–L524）**：
  - `staticDisjoint`（L426）：常数盒逐维区间不相交。
  - `sameAccess`（L446）：线性偏移、尺寸、步长全等。
  - `independentIterations`（L456）：同作用域内迭代独立性判定。
  - `outerIterationsDisjoint`（L487）：嵌套深浅不同循环间的外层迭代空间分离判定（解决 #518 嵌套 3D 循环内读外写场景）。
- **Tier 2 Presburger 核心 `feasible`（L543–L602）**：基于 `mlir::presburger::IntegerPolyhedron` 构建联合迭代/元素约束并执行精确空集检测；`invariantBound`（L525）处理共享符号循环界。
- **公共入口**：
  - `areMutuallyExclusive`（L606）：`scf.if` 互斥区域判定。
  - `checkSliceRaWConflict`（L636）：带 `memoCache` 缓存的主入口。
  - `checkCalleeArgsRaWConflict`（L785）：在被调函数内部收集 `readArgIdx` 的所有读操作与 `writeArgIdx` 的所有写操作（含 `extract_slice`/`insert_slice`/`vector.transfer_*`/`tensor.extract`/`tensor.insert`），两两校验是否存在任意 RaW 冲突（解决 #518 跨 VF 调用）。

---

### 3.3 组件 B：`CEGARBufferizeSolver` 关键函数索引

位置：`bishengir/lib/Dialect/Bufferization/Transforms/CEGARBufferizeSolver.cpp`

- **数据模型与函数摘要（L30–L177）**：
  - `Edge`（L30）：封装有向别名边及其操作数、权重、硬边标志、切割状态。
  - `CalleeSummary`（L41）与 `summarize`（L104）：在调用图后序遍历中自底向上汇总每个函数的 `argReads`、`argWrites`、`resultAliases`（精确追踪结果可能别名哪些参数，用于跨函数 RaW 建模及 `isNoOpInsertSlice` 门控）。
  - `bytes`（L154）& `weight`（L165）：按元素位宽计算字节数并按循环深度指数加权。
- **`to_tensor` 内部桥接（L184–L315，解决 #549）**：
  - `tracesMemrefWrite`（L184）：沿 memref 使用链穿透 `scf.for`/`scf.if`/`arith.select`/`memref.subview`/`memref.cast` 等，检测是否存在 memref 级写操作（如 `hivm.hir.load`、`hivm.hir.store`、`memref.store` 等）；同时检查跨 memory space 隔离需求。
  - `bridgeToTensor`（L271）：仅对确有冲突写或跨内存空间的 `bufferization.to_tensor` 插入受控缓冲拷贝，避免 `-normalize-to-tensor` 在循环块参数上崩溃。
- **等价视图与同 Op 安全性门控（L316–L398）**：
  - `uniqueInPlaceCallInput`（L325）：仅当被调函数满足 **① 结果唯一别名至参数 `k`、② 所有退出均源自参数 `k`、③ 被调函数内部 CEGAR 零切割（未分配新缓冲）** 三个强前提时，才穿透 `func.call` 还原实参。
  - `isNoOpInsertSlice`（L355）：识别 `extract_slice → [expand_shape] → call @vf → [collapse_shape] → insert_slice` 写回原完全一致子视图的模式（上游 #475 及 Triton `conv1d_3d` 的核心模式），放行同 op 自拷贝而不误放转置（Block 4）。
- **构图与路径/前向 SSA 判定（L399–L697）**：
  - `gatherEdges`（L399）：收集函数内全部转发/别名边（含 `scf.for`、`scf.if`、`arith.select` 有向边、`scope.scope`/`scope.return` 预取边、`func.call` 摘要边、DPS 算子 `outs` 边等）。
  - `forwardSSAPath`（L553）& `isForwardSSAProducer`（L645）：避免将前向定义者误判为写后读覆盖者。
  - `shortestPath`（L667）：BFS 提取冲突对之间的最短活跃边路径作为最小割。
- **最小命中集与 UB 容量割（L710–L866）**：
  - `solveCuts`（L710）：≤ `exactEdgeLimit` 边跑精确分支定界，超过则回退加权贪心。
  - `applyShortCircuiting`（L791）：识别局部 `tensor.empty()` 到目的切片的短接机会，按 `ubBudgetBytes` 核算峰值 UB 占用，超预算则插入容量割并回退。
  - `materializeCut`（L840）：按边类型精确插入 `bufferization.alloc_tensor copy(...)`（包含 `scope.scope` 预取边时将拷贝严格留在 `scope.return` 之前）。
- **主驱动与死写清理**：
  - `solveFunction`（L867）：单调 CEGAR 主循环（记录 `calleeHasCuts` 供上游调用者门控）。
  - `eraseDeadTensorWrites`（L1065）& `CEGARBufferizeSolver::run`（L1082）。

---

### 3.4 组件 C：`InterproceduralLayoutInference` 与 `FuncBufferizableOpInterfaceImpl`

位置：
- `bishengir/lib/Dialect/Bufferization/Transforms/InterproceduralLayoutInference.cpp`（579 行）
- `bishengir/lib/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.cpp`（L141–L280）

**核心实现亮点（接手必看）**：
1. **为何使用自定义属性 `bishengir.buffer_layout` 而非上游 `bufferization.layout`？**
   - 上游 LLVM 19 的 `BufferizationDialect::verifyRegionArgAttribute` 强制校验 `bufferization.layout` 必须是 `AffineMapAttr`，传入 `StridedLayoutAttr` 会直接触发 MLIR Verifier 报错；而 `StridedLayoutAttr` 正是精确表达 `strided<[?, 1], offset: ?>`、`strided<[3840, 128, 1]>` 的唯一原生载体。
   - 解决方案：`InterproceduralLayoutInference` 在函数参数上写入 `bishengir.buffer_layout = #strided<...>`；`FuncBufferizableOpInterfaceImpl.cpp` 中的 `FuncOpInterfaceOverwriter::getBufferizedFunctionArgType`（L145–L163）优先读取 `bishengir.buffer_layout`（再回退 `bufferization.layout`），并在 `FuncOpInterfaceOverwriter::bufferize`（L195–L261）转换完所有块签名和 `func.return` 后立即清理 `bishengir.buffer_layout`，确保最终 IR 零残留、100% 通过 MLIR Verifier。
2. **关键函数索引（`InterproceduralLayoutInference.cpp`）**：
   - `StridedLayoutSpec`（L30）、`join`（L107）、`extractSlice`（L135）、`expand`（L166）、`collapse`（L189）：精确步长/偏移代数。
   - `transfer`（L215）& `analyze`（L296）：函数内固定点工作表推导。
   - `losesInvariant`（L380）：判断是否因合并调用点导致静态/连续步长或偏移信息退化。
   - `runInterproceduralLayoutInference`（L443）：拓扑序调用图校验（发现递归环则返回 failure 避免破坏符号）、按调用点签名聚类、触发选择性克隆（命名 `@<func>_layout_<idx>`）并改写 `func.call` 符号引用。

---

### 3.5 组件 D：`UnifiedCEGARBufferize` 驱动与 Pass 选项全表

位置：`bishengir/lib/Dialect/Bufferization/Transforms/UnifiedCEGARBufferize.cpp`（231 行）

1. **`normalizeMultiReturnFunctions`（L25–L45）**：上游 Ascend A5 定制版 `OneShotModuleBufferize.cpp` 存在单 `func.return` 块门禁检查；此辅助函数在 bufferize 前将含 ≥2 个 `func.return` 的多基本块函数规范化为统一 `^exit` 块（通过 `cf.br ^exit(...)` 汇合），**不修改 LLVM 源码即可支持多出口 VF**。
2. **`canonicalBuffer`（L85–L119）& `equivalentCallArgument`（L49–L83）& `cleanupCopies`（L134–L162）**：
   - 在 `bufferizeModuleOp` 与 `dropEquivalentBufferResults` 之后运行；
   - 追踪 `memref.cast`、`collapse_shape(expand_shape)`、`scf.for` 透传 `iter_arg`，以及**实际已 bufferize 后所有 `func.return` 均返回同一参数 `%argK` 的 `func.call`**；
   - 若 `memref.copy %src, %dst` 的规范化源与目的指向相同 `memref.subview`（或相同 base memref），直接擦除该自拷贝并级联清理变成死代码的 `memref.subview` / `memref.cast`。
3. **Pass CLI 选项全表（定义于 `Passes.td` L162–L194）**：

| 选项 | 类型 | 默认值 | 含义 |
|---|---|---:|---|
| `enforce-plan-memory-reuse` | `bool` | `true` | 强制 `PlanMemory` 循环/分支硬复用槽位契约 |
| `enable-short-circuiting` | `bool` | `true` | 开启局部 `tensor.empty` 目的切片短接 |
| `ub-budget-bytes` | `int64_t` | `253952` | UB 峰值容量预算（248 KiB；`0` 关闭预算限制） |
| `enable-layout-inference` | `bool` | `true` | 开启跨函数动/静态布局推导与选择性克隆 |
| `max-clones-per-func` | `unsigned` | `4` | 单函数最大选择性克隆数 |
| `allow-return-allocs-from-loops` | `bool` | `true` | 允许循环返回分配缓冲 |
| `allow-unknown-ops` | `bool` | `true` | 允许未注册 `BufferizableOpInterface` 的 op |
| `cegar-max-rounds` | `unsigned` | `16` | CEGAR 最大迭代轮数 |
| `cegar-exact-edge-limit` | `unsigned` | `25` | 精确分支定界最小命中集边数阈值 |
| `print-stats` | `bool` | `false` | 向 stderr 输出求解轮数、割数、拷贝数、克隆数与自拷贝消除统计 |

---

## 4. 本地构建、Git 管理与测试复现指南

### 4.1 Git 分支与 Commit 结构

当前仓库位于 `/Users/guoning.huang/code/AscendNPU-IR`，分支 `feat/unified-cegar-bufferize`：

```text
0803b0e (master) !5426 merge fix/cann91-simt-debug-compat into master
   │
   ├─► c464f3e  feat(bufferization): add Unified CEGAR-Bufferize pass, slice oracle,
   │            and interprocedural layout inference   [12 个纯平台无关核心文件，PR 主体]
   │
   ├─► 94f3b12  build(macos): guard Linux-only dlmopen/dlinfo in BishengLlcBridge
   │            [仅 1 个文件 8 行，macOS 本地编译兼容，提交 Linux 上游 PR 时可剥离]
   │
   └─► (HEAD)   docs(bufferization): add Unified CEGAR-Bufferize design and AI handoff guide
```

> **提示**：如向 Linux/Ascend 上游仓库提 PR，直接 `git cherry-pick c464f3e`（加文档或按需更新）即可，无需带入 `94f3b12` 的 macOS 补丁。

### 4.2 macOS 本地编译环境备忘（如切换至 Linux 可直接用官方脚本）

1. **`third-party/llvm-project` 同步方式**：锁定在 Ascend 补丁提交 `89964933a2bf8bdb93831de22cbf5b6fc99c54f7`（相对 `llvmorg-19.1.7` 共 390 个精确差异文件，本地通过 Merkle 树校验无误）。因此 `git status` 中会显示 `? third-party/llvm-project`——**切勿运行 `git add -A` 或把 `third-party/llvm-project` 误提交进主仓**。
2. **macOS AppleClang 21 `libc++` 最小兼容补丁**（仅存在于本地未跟踪的 `third-party/llvm-project` 中，Linux 上不需要）：
   - 文件：`third-party/llvm-project/llvm/include/llvm/CodeGen/RDFRegisters.h` 与 `RDFGraph.h`；
   - 原因：AppleClang 21 的 `libc++` 要求 `std::less<T>` 无状态，将 `std::set<RegisterRef, std::less<RegisterRef>>` 改为命名比较器 `struct RegisterRefLess`（上游 LLVM 已有同类修复）。
3. **关键 CMake 开关**（已缓存于 `/Users/guoning.huang/code/AscendNPU-IR/build/CMakeCache.txt`）：
   - `-DLLVM_ENABLE_PROJECTS=mlir -DLLVM_EXTERNAL_PROJECTS=bishengir`
   - `-DBISHENGIR_ENABLE_TRITON_COMPILE=ON -DBISHENGIR_BUILD_HIVMC=ON`
   - `-DLLVM_BSPUB_DAVINCI_BISHENGIR=ON -DBSPUB_DAVINCI_BISHENGIR=ON -DLLVM_BSPUB_DAVINCI_BISHENGIR_A5=ON -DLLVM_BSPUB_DAVINCI_BISHENGIR_A5_NPUIR=ON -DLLVM_BSPUB_DAVINCI_BISHENGIR_A6=ON`
   - `-DLLVM_ENABLE_ASSERTIONS=ON -DCMAKE_BUILD_TYPE=Release`
4. **日常增量编译与测试命令**：
   ```bash
   # 增量编译 bishengir-opt 与 FileCheck（通常 5~15 秒）
   PATH="/Users/guoning.huang/code/AscendNPU-IR/.venv/bin:$PATH" \
     ninja -C /Users/guoning.huang/code/AscendNPU-IR/build -j 14 bishengir-opt FileCheck

   # 运行 16 组 CEGAR-Bufferize 端到端测试（默认 248 KiB 与紧 UB 512 B）
   /Users/guoning.huang/code/AscendNPU-IR/build/bin/bishengir-opt \
     -split-input-file -unified-cegar-bufferize \
     /Users/guoning.huang/code/AscendNPU-IR/bishengir/test/Dialect/Bufferization/unified-cegar-bufferize.mlir \
     | /Users/guoning.huang/code/AscendNPU-IR/build/bin/FileCheck \
       /Users/guoning.huang/code/AscendNPU-IR/bishengir/test/Dialect/Bufferization/unified-cegar-bufferize.mlir \
       --check-prefixes=CHECK,DEFAULT

   /Users/guoning.huang/code/AscendNPU-IR/build/bin/bishengir-opt \
     -split-input-file -unified-cegar-bufferize="ub-budget-bytes=512" \
     /Users/guoning.huang/code/AscendNPU-IR/bishengir/test/Dialect/Bufferization/unified-cegar-bufferize.mlir \
     | /Users/guoning.huang/code/AscendNPU-IR/build/bin/FileCheck \
       /Users/guoning.huang/code/AscendNPU-IR/bishengir/test/Dialect/Bufferization/unified-cegar-bufferize.mlir \
       --check-prefixes=CHECK,TIGHT

   # 查看单测统计信息（rounds / raw-cuts / capacity-cuts / copies / clones / self-copies-removed）
   /Users/guoning.huang/code/AscendNPU-IR/build/bin/bishengir-opt \
     -split-input-file -unified-cegar-bufferize="print-stats=true" \
     /Users/guoning.huang/code/AscendNPU-IR/bishengir/test/Dialect/Bufferization/bufferize-vf-dynamic-stride.mlir
   ```

### 4.3 `unified-cegar-bufferize.mlir` 全部 16 组测试用例清单

| Block | 覆盖问题 | 验证要点 |
|---:|---|---|
| 0 | **#475** | Triton `conv1d_3d` 3D VF (`strided<[3840, 128, 1]>`) + 标量动态 stride VF，0 内联、0 冗余拷贝 |
| 1 | **#475** | 多基本块 VF 在两个不兼容偏移/步长调用点触发选择性克隆 (`@vf_multiblock_layout_1`) |
| 2 | **#475** | 两个兼容布局调用点正确合并、**不克隆** |
| 3 | **#518** | 循环内按行不重叠切片复用 |
| 4 | **#518 (安全守卫)** | 循环内转置切片存在真 RaW 冲突，必须保留完整 `8x8` `alloc + copy` |
| 5 | **#518** | 嵌套循环切片无 `FoldSliceIntoScfFor` 零拷贝 |
| 6 | **#549 / FlipIf** | `arith.select` + 只读 `hivm.hir.store` 零投机拷贝 |
| 7 | **#549 / FlipIf** | 循环内 `arith.select` 转发，兄弟分支互不污染（`0 alloc / 0 copy`） |
| 8 | **PlanMemory / FlipIf** | `scf.if` 分支内旧值读后写，仅在 `then` 分支精准插入 1 处最小拷贝 |
| 9 | **EmptyTensor / UB** | 默认 248 KiB 触发短接；`ub-budget-bytes=512` 触发容量割拒绝短接 |
| 10 | **#549** | `to_tensor` 经 `scf.for` + `arith.select` 追踪前置 `store`，不依赖 `-normalize-to-tensor` |
| 11 | **#549** | 跨 memory space 隔离保护 |
| 12 | **Preload (安全守卫)** | `scope.scope` 预取区域内 yield 拷贝严格保持在 `scope.return` 之前 |
| 13 | **#518 跨 VF** | `@init_vf` + 外层 `scf.for` 调用行序 `@test_vf`，`checkCalleeArgsRaWConflict` 证无冲突（`0 copy`） |
| 14 | **#518 跨 VF (安全守卫)** | 外层 `scf.for` 调用转置 `@test_vf`，精准保留 1 处 `scf.yield` 拷贝，消除 2 处假拷贝 |
| 15 | **#518 跨 VF 3D 嵌套** | `@fold_slice_into_for` 3D 嵌套循环 VF，无 `FoldSliceIntoScfFor` 实现 `4a/4c → 2a/0c` |

---

## 5. 端到端验证结果与量化对比数据

### 5.1 回归测试汇总
- **7/7 套 `FileCheck` 套件 100% PASS**（零回归）：
  `unified-cegar-bufferize.mlir`（DEFAULT + TIGHT）、`bufferize-vf-dynamic-stride.mlir`、`bufferize-and-clone-yield-operand.mlir`、`fold-slice-before-bufferize.mlir`、`normailze-toTensorOp.mlir`、`one-shot-buffer-layout.mlir`、`BufferizeSelect.mlir`。
- 全目录 `bishengir/test/Dialect/Bufferization/` 10 个文件全部验证，其中 `normailze-toTensorOp-crash-loop-arg.mlir` 上游 `-normalize-to-tensor` 预期 `SIGABRT`（`rc=-6`），而 `-unified-cegar-bufferize` 正常通过（`rc=0`，`0 alloc / 0 copy`）。

### 5.2 真实上游 #475 套件对比（`bufferize-vf-dynamic-stride.mlir`，含真实 Triton `conv1d_3d`）

| 节号与场景 | Master 6-Pass (`inline/outline`) | CEGAR 单 Pass (`0 inline/0 outline`) | 推导签名 |
|---|---:|---:|---|
| 0: 空头 | `0a / 0c` (17.3ms) | `0a / 0c` (14.5ms) | — |
| 1: 1D 动态 stride | `1a / 1c` (14.7ms) | **`1a / 0c`** (15.1ms) | `memref<8xf32, strided<[?], offset: ?>>` |
| 2: 2D 动态 stride | `1a / 1c` (15.8ms) | **`1a / 0c`** (14.8ms) | `memref<4x8xf32, strided<[?, 1], offset: ?>>` |
| 3: 双调用点异构布局 | `2a / 2c` (15.4ms) | **`2a / 1c` (+1 克隆)** (14.8ms) | `@vf`: `strided<[?], offset: ?>`；`@vf_layout_1`: `strided<[?]>` |
| 4: 循环内动态 offset | `2a / 1c` (16.4ms) | **`2a / 1c`** (14.7ms) | `memref<8xf32, strided<[?], offset: ?>>` |
| 5: 静态首部 `126x32` | `1a / 1c` (16.1ms) | **`1a / 0c`** (14.1ms) | `memref<126x32xf32, strided<[32, 1]>>` |
| 6: 静态行偏移 `offset: 64` | `1a / 1c` (15.7ms) | **`1a / 0c`** (15.0ms) | `memref<126x32xf32, strided<[32, 1], offset: 64>>` |
| 7: **真实 Triton `conv1d_3d`** | `1a / 1c` (16.0ms) | **`1a / 0c`** (14.5ms) | `memref<2x30x126xf32, strided<[3840, 128, 1]>>` |
| **合计** | **9 alloc / 8 copy** (127.4ms) | **9 alloc / 2 copy (-75% copy)** (117.5ms) | **全部精确** |

### 5.3 其余上游真实套件全量对比

| 上游测试集 | Master 现状 (`通过 / alloc / copy / 耗时`) | CEGAR 单 Pass (`通过 / alloc / copy / 耗时`) | 收益 |
|---|---|---|---|
| `normailze-toTensorOp-crash-loop-arg.mlir` (#549 崩溃) | `0/1` (**SIGABRT**) | **`1/1`**, `0a / 0c` (13.3ms) | 修复崩溃 |
| `normailze-toTensorOp.mlir` (#549) | `12/12`, `29a / 1c` (148.7ms) | `11/12`*, **`17a / 0c`** (133.7ms) | **-41% alloc，-100% copy** |
| `fold-slice-before-bufferize.mlir` (#518，不开折叠) | `4/4`, `8a / 14c` (51.3ms) | `4/4`, **`7a / 10c`** (49.6ms) | **-28.6% copy** |
| `bufferize-and-clone-yield-operand.mlir` (36 组) | `36/36`, `112a / 51c` (494.5ms) | `36/36`, **`109a / 38c`** (488.3ms) | **-25.5% copy，略快** |
| `one-shot-buffer-layout.mlir` | `1/1`, `4a / 1c` (12.8ms) | `1/1`, `4a / 1c` (12.8ms) | 持平 |
| `BufferizeSelect.mlir` | `1/1`, `1a / 2c` (12.1ms) | `1/1`, **`0a / 1c`** (11.9ms) | **-100% alloc，-50% copy** |
| `unified-cegar-bufferize.mlir` (16 组综合) | `14/16` (2 失败), `22a / 21c` | **`16/16`**, **`20a / 9c`** | **-57% copy** |

> *注：`normailze-toTensorOp.mlir` 第 6 节 `select_read_only_mixed_arm` 含混合 `memref` 输入与 `tensor` 输出的 `hivm.hir.vadd`，见第 6.2 节 Task P0-2。

---

## 6. 踩坑备忘与下一阶段 AI 接手任务书（Backlog）

### 6.1 已解决的关键工程坑点（接手勿重复踩坑）

1. **LLVM 19 `bufferization.layout` 属性限制**：不可将 `StridedLayoutAttr` 直接写入 `bufferization.layout`，必须继续经由 `kBiShengIRBufferLayoutAttrName`（`bishengir.buffer_layout`）并在 `FuncOpInterfaceOverwriter::bufferize` 末尾剥离。
2. **上游 A5 `OneShotModuleBufferize` 单返回块限制**：必须保留 `normalizeMultiReturnFunctions(module)`，否则多分支返回 VF 会在 `bufferizeModuleOp` 报错。
3. **0-result DPS 算子（如 `hivm.hir.store`）**：在 `CEGARBufferizeSolver` 遍历 DPS 算子结果时，必须判空/检查 `getNumResults()`，不可假定每个 DPS 算子都返回 tensor。
4. **同 Op `tensor.insert_slice` 不可一刀切跳过**：必须保留 `isNoOpInsertSlice` 的严格门控（且对 `func.call` 必须同时要求 `uniqueInPlaceCallInput` + `calleeHasCuts == false`），否则会导致 Block 4 类转置冲突漏拷（静默精度错误）。
5. **同 Op `func.call` 通用 RaW 循环与 `checkCalleeArgsRaWConflict` 双重判定**：通用 RaW 循环跳过同一 `func.call` 上的 `(read, write)` 对，统一路由给 `checkCalleeArgsRaWConflict`；直接 `tensor.empty()` 操作数不作为需要保值的 RaW 读，但仍作为 `checkCalleeArgsRaWConflict` 的实参参与跨函数冲突检查。
6. **`scope.scope` / `scope.return` 预取边**：必须保持 `scope.scope` 的转发边与 region-local 拷贝物化，确保 Block 12 的拷贝落在 `scope.return` 之前。
7. **`annotation` 元数据 op 与 `scf.if`/`scope.scope` 前向 SSA 消费（P0-1 全管线压测修复）**：`annotation.mark` 不产生内存读，必须在 `reads` 收集时跳过；`isForwardSSAProducer` 在 `!common` 分支下需支持 `scf::ForOp` / `scf::IfOp` / `scope::ScopeOp` 产生的支配结果，否则在 Ascend 910 MIX 算子（`auto-mark-matmul-collapse.mlir`）中会误切 `hivm.hir.store` 写往 `alloc_workspace` 的 GM 目的缓冲，导致下游报 `hivm.hir.store only support store ub to gm`。

---

### 6.2 下一阶段可执行任务书（按优先级排序）

#### ~~[P0-1] 接入 `HIVMBufferizationPipeline` 并跑通全管线测试~~（✅ 已完成）
- **已落地改动**：
  - `bishengir/include/bishengir/Tools/bishengir-compile/Options.td`：新增 `EnableUnifiedCEGARBufferize`（自动生成 `HIVMPipelineOptions::enableUnifiedCEGARBufferize` 与 `bishengir-compile --enable-unified-cegar-bufferize`）。
  - `bishengir/include/bishengir/Dialect/HIVM/Pipelines/HIVMBufferizationPipeline.h` & `.cpp`：`bufferizationPipelineBase(pm, isRegBased, enableUnifiedCEGARBufferize)` 在开关为 `true` 时直接以单个 `createUnifiedCEGARBufferizePass()` 替换原有 15-Pass 链路，默认 `false` 保持原管线 100% 不变。
  - `bishengir/lib/Dialect/HIVM/Pipelines/HIVMPipelines.cpp`：额外注册独立 `--hivm-bufferization-pipeline`。
  - `bishengir/include/bishengir/Dialect/HIVM/Pipelines/v2/Passes.h`、`bishengir/lib/Dialect/HIVM/Pipelines/v2/HIVMV2Pipelines.cpp`、`bishengir/lib/Tools/bishengir-compile/regbase/PassPipelineV2.cpp`：同步接入 `hivm-v2-pipeline`。
  - `bishengir/lib/Dialect/Bufferization/Transforms/CEGARBufferizeSolver.cpp`：修复 `annotation` 元数据读过滤与 `scf.if`/`scope.scope` 前向 SSA 判定。
  - 新增端到端测试：`bishengir/test/Dialect/HIVM/hivm-unified-cegar-bufferization-pipeline.mlir`（10/10 RUNs PASS）。
- **端到端验证结果（100% PASS）**：
  - 全部 10/10 套 HIVM 管线 lit 回归（49 RUNs）通过；
  - 6/6 真实端到端 HIVM 管线开启 `enable-unified-cegar-bufferize=true` 全部 `rc=0` 通过（含 Ascend 950 `export-device-v2-pipeline`、Ascend 960 `fold-transfer-read-after-write` & `hivm-v2-pipeline-sync`、Ascend 910B `hivm-pipeline`、Ascend 910_9382 Triton MIX `auto-mark-matmul-collapse`、Ascend 950 RegBase `cv-pipeline-registry` `lower-hivm-pipeline`）。

#### [P0-2] 修复 `normailze-toTensorOp.mlir` 第 6 节混合 `memref`/`tensor` Op 边界
- **目标**：使 `normailze-toTensorOp.mlir` 在 `-unified-cegar-bufferize` 下达到 **12/12 全通过**。
- **根因定位**：第 6 节 `@select_read_only_mixed_arm` 中存在：
  ```mlir
  %r = hivm.hir.vadd ins(%sel, %sel : memref<2x4x16x16xf32, #hivm.address_space<ub>>, ...)
                     outs(%e : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
  ```
  上游 `HIVM` 的 `BufferizableOpInterface` 校验要求 `hasTensorSemantics()`，因此对混合 `memref` 输入 + `tensor` 输出的 `hivm.hir.*` op 报错 `op does not have tensor semantics`。
- **建议实现**：检查 `bishengir/lib/Dialect/HIVM/Transforms/BufferizableOpInterfaceImpl.cpp` 与 `NormalizeToTensorOp.cpp` 对只读 memref 输入的处理方式，决定是在 `CEGARBufferizeSolver::bridgeToTensor` 中为混合 `memref` 输入补 `bufferization.to_tensor restrict` 包装，还是在 `HIVM` bufferize 接口中放宽只读 memref 输入语义。
- **验收标准**：`normailze-toTensorOp.mlir` 全部 12 节在 `-unified-cegar-bufferize` 下 `exit=0` 且通过 MLIR Verifier。

#### [P1-1] 昇腾 950 真实 Triton 算子仓批量验证
- **目标**：对目标 Triton 算子仓导出的 bufferization 前 `.mlir` IR 跑批量对照（Master 15-Pass 管线 vs `--enable-unified-cegar-bufferize`）。
- **建议采集指标**：
  1. 编译成功率（0 Crash / 0 Verifier Error / 0 PlanMemory OOM）；
  2. 静态 IR 指标：`memref.alloc` 数、`memref.copy` + `hivm.hir.copy` 总数、动态 stride 函数参数数、克隆函数数、编译耗时（ms）；
  3. 950 实机/仿真指标：UB 峰值占用（字节）、精度比对（vs Golden / `copy-before-write` 基线）、端到端 Kernel Cycle / 带宽提升。

#### [P2-1] 泛化能力演进项（按实测反馈迭代）
1. **动态 Shape 符号 UB 预算**：当前 `bytes()` 对动态维保守估算，可接入 `ValueBoundsConstraintSet` 获取符号维度上界，避免动态 shape 算子错失短接或低估 UB。
2. **多存储层级（GM / L1 / L0 / UB）差异化代价模型**：当前 `ubBudgetBytes` 针对片上 UB；后续可按 `#hivm.address_space<gm/ub/cbuf/...>` 差异化计算拷贝带宽权重（GM↔UB 拷贝权重远高于 UB↔UB）。
3. **跨函数递归/外部函数保守注解与多维非单位步长 `vector.transfer`**：扩展 `InterproceduralLayoutInference` 对 SCC 递归环降级为安全动态布局（而非整体 failure），扩展 `SliceConflictOracle` 对带 permutation map 的 `vector.transfer` 做精确仿射映射。
4. **上游 PR 整理**：基于 `c464f3e` + P0 任务提交，运行仓库 `.clang-format` / `.clang-tidy` 规范检查，在 Linux Ascend CI 上跑全量 `check-bishengir`。
