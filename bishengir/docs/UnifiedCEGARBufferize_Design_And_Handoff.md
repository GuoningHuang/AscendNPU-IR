# Unified CEGAR-Bufferize 技术方案、工程实现与 AI 接手交接文档

> **文档定位**：本文档面向后续接手开发、评审或做昇腾 950 Triton 算子仓验证的工程师与 AI Agent，完整沉淀 **AscendNPU-IR 统一精确 Bufferization 方案（`-unified-cegar-bufferize`）** 的背景问题、核心优化理论、代码级工程实现、构建与复现方式、实测对比数据，以及下一阶段可直接执行的工程任务书。
>
> **状态快照（2026-11-26，全仓长尾收口完成，alloc/copy 双降且 0 回归，已具备完整揭榜与实机上板条件）**：单 Pass `-unified-cegar-bufferize`、完整 **HIVM 管线接入（`--enable-unified-cegar-bufferize`）** 与 **2,659 模块全仓长尾优化** 均已完成落地并通过验证：
> - **真实 ARM64 CPU 差分执行验证**：**20/20** 对抗性算子（默认 248 KiB + 紧 512 B UB 共 40 个原生可执行二进制）逐元素与数学真值 / `copy-before-write` 金标准 **0 静默精度错**；
> - **2,659 个开源仓真实 tensor 模块全量压测**：CEGAR 通过 **2,532** 个（比 Master 多通过 **41** 个）、**Master 通过而 CEGAR 失败 = 0**、**CEGAR 独有崩溃 = 0**、2,491 公共通过模块实现 **`alloc` (`5517→5449`, `-1.2%`) 与 `memref.copy` (`916→670`, `-26.9%`, 净省 246 次) 双降**，且编译耗时更快（`58.97s→58.54s`）；
> - **全部回归**：**7/7** Bufferization（17/17 组）+ **10/10** HIVM 管线（49 RUNs）+ **6/6** 真实全管线开启 CEGAR 端到端 100% PASS。
>
> 下一阶段直接进入 **P1-1（在昇腾 950 实机 + 外部指定 Triton 算子仓开展精度/UB/Cycle 验收）**。

---

## 0. 60 秒上下文快照（接手 AI 必读）

| 项目 | 精确值 / 路径 |
|---|---|
| 本地代码仓库 | `/Users/guoning.huang/code/AscendNPU-IR` |
| 工作分支 | `feat/unified-cegar-bufferize`（基于上游 `master` `0803b0e`） |
| 核心 Commit 拆分 | 纯平台无关代码提交（Linux/950 上游可直接按序 cherry-pick）：<br>`c464f3e`（12 个核心实现与测试）→ `38bc1f4`（P0-1 全 HIVM 管线接入）→ `24da7d6`（P0-2 混合 DPS 规范化）→ `7e2834f`（2,659 模块压测硬化）→ `093f2dc`（长尾收口，全仓 `copy -26.9%` / `alloc -1.2%`）<br>macOS 本地编译专用（提 Linux PR 时剥离）：`94f3b12`（仅 `BishengLlcBridge.cpp` 8 行）<br>设计文档提交：`c9dfdc5` → `7f271b2` → `2b19ae3` → 本次最终全篇校验提交 |
| LLVM/MLIR 基线 | `third-party/llvm-project` 锁定版本 `llvmorg-19.1.7` + Ascend 补丁 SHA `89964933a2bf8bdb93831de22cbf5b6fc99c54f7`（**零改动 LLVM bufferization 源码**） |
| 已编译可执行文件 | `/Users/guoning.huang/code/AscendNPU-IR/build/bin/bishengir-opt`<br>`/Users/guoning.huang/code/AscendNPU-IR/build/bin/FileCheck`<br>`/Users/guoning.huang/code/AscendNPU-IR/build/bin/mlir-translate` |
| 核心 CLI 入口 | 单 Pass：`-unified-cegar-bufferize`（支持 `=print-stats=true`、`=ub-budget-bytes=512`）<br>管线开关：`--enable-unified-cegar-bufferize`（`bishengir-compile`）或 `enable-unified-cegar-bufferize=true`（`--hivm-bufferization-pipeline` / `--lower-hivm-pipeline` / `--hivm-v2-pipeline` / `--optimize-hivm-pipeline`） |
| 一键增量编译命令 | `ninja -C /Users/guoning.huang/code/AscendNPU-IR/build -j 14 bishengir-opt FileCheck` |
| 辅助工作区脚本 | `/Users/guoning.huang/Documents/deepseek-harness/default-workspace/sync_build_and_test.py`（注：代码已直接提交到 Git 仓库，后续接手者可直接改 `/Users/guoning.huang/code/AscendNPU-IR`） |

**核心原则（继续开发必须遵守）**：
1. **不要修改 `third-party/llvm-project` 中的 MLIR bufferization 源码**——所有扩展都通过 `bishengir` 自身 Pass 与 `RegisterOpInterfaceOverride` 完成。
2. **Soundness-First（安全性优先）**：`SliceConflictOracle` 的 `UnknownFallback` 必须永远当作冲突处理；任何消除拷贝的优化都必须能通过 `unified-cegar-bufferize.mlir` 中的 Block 4（循环内转置冲突）、Block 14（跨 VF 转置冲突）、Block 9（512 B 紧 UB 预算）和 Block 12（`scope.scope` 预取）安全守卫测试。

---

## 1. 一开始到底存在什么问题？（问题定义、具体 IR 案例与根因剖析）

### 1.1 业务背景：为什么 Bufferization 是昇腾 950 编译器（AscendNPU-IR）的关键瓶颈？

在 AscendNPU-IR 编译 Triton / HFusion / HIVM 算子的链路中，中端优化运行在**不可变值语义（SSA `tensor`）**上，而昇腾 NPU 硬件执行的是**显式地址、可变内存语义（`memref`）**。**Bufferization（缓冲化）**承担将 `tensor` 降级为 `memref` 并决定“哪些张量可以原地复用（In-place）、哪些地方必须分配新缓冲并拷贝（Out-of-place `alloc + copy`）、函数边界的 `memref` 步长布局（Layout）是什么”的核心职责。

在昇腾 950 架构上，Bufferization 决策失误会带来**三重直接硬件代价**：
1. **片上 UB（Unified Buffer，约 248 KiB）溢出或迫使切分退化**：每多出 1 个冗余 `memref.alloc`，就挤占宝贵的片上 UB 空间，轻则破坏双缓冲（Multi-Buffer）/ 预取（Preload），重则导致 `PlanMemory` 规划失败（OOM）。
2. **片上带宽与算力浪费**：每多出 1 个冗余 `memref.copy`（降级为 `hivm.hir.copy`），都会插入额外的搬运指令与同步屏障（`pipe_barrier` / `set_flag` / `wait_flag`）。
3. **向量化退化与跨函数重排**：在 RegBase（基于寄存器/Vector Function）编译流下，算子常被拆分为多个带 `hivm.vector_function` 的子函数（VF）；如果跨函数边界无法推导出精确的 `strided<[...], offset: ...>` 布局，要么被迫在调用前拷贝成连续布局（额外 copy），要么退化为全动态步长 `strided<[?, ?], offset: ?>`（丢失内轴连续性 `stride = 1`，导致向量指令无法对齐发射）。

基于这一背景，原始技术诉求明确提出四项硬要求：
- **精确的 Tensor 数据流分析**：支持 bufferize **不产生冗余 `alloc` 和 `copy`**；
- **跨函数边界动/静态 Layout 精确推导**：支持 `bufferize-function-boundaries` 场景下的动、静态布局正确推导；
- **统一在 Bufferize 内完成并支持泛化场景**：摆脱大量针对特定模式的外围预处理补丁 Pass；
- **端到端验证目标**：在昇腾 950 平台上基于开源 `AscendNPU-IR`，在指定关键 Triton 算子仓上验证有效。

---

### 1.2 根因总纲：MLIR 原生 One-Shot Bufferize 的三大结构性盲区

`AscendNPU-IR` 基于 LLVM/MLIR 19.1.7 的 `One-Shot Bufferize`。随着昇腾 950 RegBase、Triton 复杂算子（动态切片、嵌套循环、多分支、跨 VF 调用、混合 `memref`/`tensor`）落地，原生算法暴露出**三个无法靠局部修补解决的结构性盲区**：

| 结构性盲区 | 原生 One-Shot Bufferize 的做法 | 导致的直接后果 |
|---|---|---|
| **盲区 1：全张量别名粒度 + 函数黑盒** | 写后读（RaW）冲突检查只看“读和写是不是指向同一张整 Tensor”，完全不分析切片坐标；遇到 `func.call` 把实参当成整张量不透明读写 | 逐行/分块写互不重叠的切片（如第 `i` 行与第 `j` 行）、跨 VF 行序处理全部被误判为 RaW 冲突，疯狂插冗余 `alloc + copy`（**Issue #518**） |
| **盲区 2：无向并查集 + 顺序贪心 + 硬件容量失明** | 用无向等价类（Union-Find）合并别名，按 IR 顺序贪心决定是否就地复用；完全没有全局最小拷贝代价模型，也不感知昇腾 248 KiB UB 上限与 `PlanMemory` 复用契约 | ① `arith.select` / `scf.if` 两臂被合并进同一无向类，写一臂污染只读兄弟臂（**`FlipIf`**）；<br>② 贪心顺序常把拷贝插在深层循环内或大张量上；<br>③ 局部 `tensor.empty` 盲目短接可能拉长大缓冲生命期撑爆 UB（**`EmptyTensorElimination`**） |
| **盲区 3：函数边界布局僵化 + `memref` 写副作用失明** | 函数边界只能在 `IdentityLayoutMap`（全静态连续）与 `FullyDynamicLayoutMap`（全动态 `?`）间二选一，且 LLVM 19 `bufferization.layout` 校验禁止 `StridedLayoutAttr`；同时张量分析完全看不见 `bufferization.to_tensor` 底层 `memref` 上的写操作 | ① 跨 VF 传入动态步长切片或非零偏移切片时，裸跑直接断言失败或被迫插重排拷贝（**Issue #475**）；<br>② `to_tensor` 底层被 `hivm.hir.load`/`store` 改写时，容易丢依赖或静默算错（**Issue #549**） |

---

### 1.3 上游 Master 的权宜之计：15-Pass 补丁链为什么越打越脆？

为了绕开上述三大盲区，当前上游 `AscendNPU-IR` master 在 `bishengir/lib/Dialect/HIVM/Pipelines/HIVMBufferizationPipeline.cpp`（L38–L103）的 `bufferizationPipelineBase` 中堆叠了 **15 个串行 Pass 补丁链**：

```text
[1]  MergeConsecutiveInsertExtractSlice       (RegBased)
[2]  NormalizeTmpBufferInVf                   (RegBased — 为 FoldSliceIntoScfFor 凑固定语法形态)
[3]  FoldSliceIntoScfFor                      (#518 补丁：把切片强塞进循环以躲开 RaW 误判)
[4]  MergeConsecutiveInsertExtractSlice
[5]  CSE
[6]  FoldExtractInsertPair                    (靠语法模式匹配消除 extract/insert 往返)
[7]  CloneTensorEmpty                         (修补 CSE 把两个 tensor.empty 合并导致的伪别名)
[8]  NormalizeToTensorOp                      (#549 补丁：预处理插 alloc_tensor 试图暴露 memref 写)
[9]  DecomposeAllocTensorCopy
[10] TensorCopyInsertion (Round 1, TopDown)   (第 1 轮贪心拷贝插入)
[11] DecomposeAllocTensorCopy
[12] TensorCopyInsertion (Round 2, TopDown)   (第 2 轮重复拷贝插入)
[13] InlineFuncToScope (hivm::isVF)           (#475 补丁：强行把 VF 内联进 caller scope 才能推步长)
[14] BufferizeModuleOp                        (强制 IdentityLayoutMap)
[15] OutlineScope (outlineMarkedScopesOnly)   (#475 补丁：bufferize 完再把 scope 外提回 VF 函数)
```

这套补丁链存在严重的**耦合与泛化缺陷**：每解决一个新算子形态就要再插一个前置语法重写 Pass；Pass 间顺序高度敏感（如 CSE 破坏 `tensor.empty` 独立性，必须紧跟 `CloneTensorEmpty`；`TensorCopyInsertion` 必须拆成两轮且卡在 `InlineFuncToScope` 之前）；而且遇到稍复杂的控制流、跨函数或多调用点立即失效甚至崩溃。

---

### 1.4 五大具体原始问题（含真实 MLIR 场景与公开 Issue 对应）

#### 问题 1：Issue #475 — 跨函数边界（VF）动/静态 Strided Layout 推导失败与内联/外提脆弱性
- **典型场景（来自真实 Triton `conv1d_3d` 与动态步长切片）**：
  ```mlir
  // Caller 从 60x128 带行 padding 的缓冲切出 60x126，再 expand 为 2x30x126 传给 VF
  %s   = tensor.extract_slice %e[0, 0] [60, 126] [1, 1] : tensor<60x128xf32> to tensor<60x126xf32>
  %exp = tensor.expand_shape %s [[0, 1], [2]] : tensor<60x126xf32> into tensor<2x30x126xf32>
  %r   = func.call @vf(%exp) : (tensor<2x30x126xf32>) -> tensor<2x30x126xf32>
  %col = tensor.collapse_shape %r [[0, 1], [2]] : tensor<2x30x126xf32> into tensor<60x126xf32>
  %o   = tensor.insert_slice %col into %e[0, 0] [60, 126] [1, 1]
  ```
- **一开始的问题**：
  1. 裸跑 `one-shot-bufferize`（`IdentityLayoutMap`）时，`%exp` 的真实步长是 `strided<[3840, 128, 1]>`（非连续），而 `@vf` 被强压成连续 `memref<2x30x126xf32>`，直接触发断言失败或被迫在调用前后各插一次整块拷贝；动态步长（如 `strided<[?, 1], offset: ?>`）同理。
  2. Master 的 `InlineFuncToScope + OutlineScope` 补丁虽然绕过了部分单调用点场景，但：① 破坏函数结构、丢失 `private` 可见性、难以泛化到多基本块/多调用点异构布局（两个调用点传不同 offset/stride 时无法按硬件不变量做最小克隆）；② 即使内联+外提后，仍然在 `insert_slice` 处遗留一次多余的 `memref.copy %RES, %DST` 自拷贝（上游 `bufferize-vf-dynamic-stride.mlir` 8 节合计仍剩 8 个拷贝）。

#### 问题 2：Issue #518 — 循环切片与跨 VF 调用的伪 RaW 冲突（冗余 alloc/copy）
- **典型场景（行序循环 & 跨 VF 嵌套循环）**：
  ```mlir
  // 外层循环反复调用行序 VF（或 3D 嵌套循环 @fold_slice_into_for）
  %0 = func.call @init_vf(%empty0)
  %1 = scf.for %k = 0 to 8 iter_args(%acc = %0) -> (tensor<16x16xf32>) {
    %tmp = tensor.empty() : tensor<16x16xf32>
    // @test_vf 内部按行 i=0..15 读 arg0[i,:]、写 arg1[i,:]，两参数访问严格逐行独立
    %next = func.call @test_vf(%acc, %tmp) -> tensor<16x16xf32>
    scf.yield %next
  }
  ```
- **一开始的问题**：
  1. 原生 One-Shot Bufferize 无法证明“第 `i` 次迭代写第 `i` 行不会覆盖第 `j > i` 次迭代要读的第 `j` 行”，也看不穿 `@test_vf` / `@fold_slice_into_for` 内部对 `arg0` 和 `arg1` 的逐行几何关系，因此在调用前、循环体和 `scf.yield` 处疯狂插入 `memref.alloc + memref.copy`（例如 3D 嵌套跨 VF 用例产生 4 个 alloc + 4 个 copy，其中一半完全冗余）。
  2. Master 的 `FoldSliceIntoScfFor` 只是语法级搬移补丁：无法跨函数分析、对复杂嵌套或混合向量读写容易失效；更危险的是，如果盲目放开冲突检查，遇到真正的**转置冲突**（读 `arg0[:, i]`、写 `arg1[i, :]`）就会漏插拷贝造成**静默精度错误**。

#### 问题 3：Issue #549 — `bufferization.to_tensor` 与底层 MemRef 写桥接缺失及预处理崩溃
- **典型场景**：
  ```mlir
  // 在循环或 arith.select 中选中 memref，经 memref 级写指令（如 hivm.hir.load/store）修改后转 tensor
  %sel = arith.select %cond, %ping, %pong : memref<16xf32>
  hivm.hir.store ins(...) outs(%sel : memref<16xf32>)
  %t   = bufferization.to_tensor %sel restrict writable : memref<16xf32>
  ```
- **一开始的问题**：
  1. 原生 Bufferize 看不见 `%sel` 底层发生过 memref 写，也无法自动处理不同 memory space（如 GM vs UB）的隔离；
  2. Master 外挂的 `-normalize-to-tensor` 预处理 Pass 既会在大量安全场景下保守插入冗余 `alloc_tensor`（上游 `normailze-toTensorOp.mlir` 多出 12 个 alloc），更在遇到循环块参数时直接触发 **`SIGABRT` 崩溃**（上游已有专门崩溃复现用例 `normailze-toTensorOp-crash-loop-arg.mlir`）。

#### 问题 4：`FlipIf` / `arith.select` 与互斥 `scf.if` 分支的兄弟污染
- **典型场景**：`%s = arith.select %cond, %a, %b`，后续仅对 `%a`（或 `%s`）做写操作，或 `scf.if` 两分支互斥更新。
- **一开始的问题**：原生无向并查集把 `%a`、`%b`、`%s` 强行揉进同一个等价类，导致只读的兄弟分支 `%b` 被错误判定与 `%a` 上的写冲突，在两臂都插入冗余 `alloc + copy`，迫使上游不得不外挂 `FlipIf` 等特殊重写。

#### 问题 5：`EmptyTensorElimination` 缺乏 UB 248 KiB 容量约束与 `PlanMemory` 联动
- **典型场景**：局部小 `tensor.empty()`（如 `128xf32`）计算后通过 `tensor.insert_slice` 写入大容器（如 `4096xf32`）。
- **一开始的问题**：直接把小 `tensor.empty()` 短接成大容器的子切片虽然能省一次 `alloc + copy`，但如果大容器提前分配导致函数内活跃缓冲峰值超过昇腾 950 的 **248 KiB UB 上限**，就会在下游 `PlanMemory` 直接编译失败；反之完全不短接又会平白多出拷贝。原有外置 `EmptyTensorElimination` Pass 完全不感知 UB 容量，无法做安全权衡。

---

## 2. 核心优化思路与形式化建模（Unified CEGAR-Bufferize 理论框架）

### 2.1 范式跃迁：为什么一套理论能“一举通吃”上述五大问题？

我们跳出“外围打 15 个语法补丁 + 内部无向贪心”的旧范式，提出 **Unified CEGAR-Bufferize（反例驱动抽象求精的统一约束化 Bufferization）** 理论框架，用**三大形式化理论支柱**在一个 Pass 内正面解决原生 One-Shot Bufferize 的三大结构性盲区：

```text
                    [ 统一 CEGAR-Bufferize 理论框架 ]
                                  │
        ┌─────────────────────────┼─────────────────────────┐
        ▼                         ▼                         ▼
  支柱 1：单调 CEGAR 最小割    支柱 2：3 层 Presburger      支柱 3：跨函数 Layout 格
  + 有向别名图 + UB 容量割      Soundness-First Oracle       + 硬件不变量门控克隆
  (CEGARBufferizeSolver)       (SliceConflictOracle)        (InterproceduralLayoutInference)
        │                         │                         │
   根治盲区 2 & 部分盲区 3：    根治盲区 1：                  根治盲区 3：
   • FlipIf / select 兄弟污染  • #518 切片级伪 RaW 冲突      • #475 跨 VF 动/静态步长
   • #549 to_tensor 写桥接     • 取代 FoldSliceIntoScfFor    • 取代 Inline/Outline 往返
   • EmptyTensor + 248KiB UB   • 跨 VF 行序/3D 嵌套零拷贝    • 多调用点零浪费选择性克隆
   • PlanMemory 硬复用契约     • 转置真冲突 100% 安全守住    • 绕开 LLVM19 layout 限制
```

### 2.2 总体工程流水线：单一 Pass 内五阶段协同

`-unified-cegar-bufferize` 将原本割裂的 15 个 Pass 收敛为**一个模块级 Pass**，按精确的数据契约串联五个阶段：

```text
输入 Tensor/混合 ModuleOp
  │
  ├─► [Phase 1] CEGARBufferizeSolver::run()
  │     ├─ 1.1 eraseDeadTensorWrites(): 不动点清理死纯张量写算子与死 tensor.empty
  │     ├─ 1.2 bridgeToTensor(): 跨 SCF/select 追踪 memref 写副作用 & memspace 隔离 (#549)
  │     ├─ 1.3 normalizeMixedTensorDpsInputs(): 规范化 hivm.hir.v* 只读 memref 输入 (P0-2)
  │     ├─ 1.4 调用图后序遍历 + summarize(): 计算被调函数精确读/写/结果别名摘要
  │     ├─ 1.5 逐函数构建有向转发/别名图 (PlanMemory 硬边 + arith.select 有向边 + while/scope + custom 不可割边)
  │     ├─ 1.6 单调 CEGAR 循环 (每轮找 RaW 冲突核心 → 逐元素同 op / 结构化锚点前向 SSA / isNoOpInsertSlice /
  │     │       SliceConflictOracle 过滤伪冲突 → cuttable 门控 + 加权最小命中集 solveCuts() → UB 248 KiB 容量割)
  │     └─ 1.7 materializeCut(): 未初始化源与只写 DPS outs 零拷贝分配 (copy=false)，其余精准物化拷贝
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

### 2.3 三大核心理论模型（形式化定义）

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
1. **预处理与混合语义规范化**：
   - `eraseDeadTensorWrites`：不动点擦除无副作用的死纯张量写入算子（`vector.transfer_write`、纯 tensor 输出 DPS 算子、随之变死的 `tensor.empty`）；
   - `bridgeToTensor`：跨 `scf.for`/`scf.if`/`arith.select` 追踪 `to_tensor` 底层的 `memref` 写与跨 memspace 隔离；对多处别名同一 memref 的 `to_tensor` 保守按写暴露处理，不阻断合法 HIVM IR；
   - `normalizeMixedTensorDpsInputs`：仅对 `hivm.hir.v*` 向量算子的只读 `MemRefType` 输入去重包装只读 `bufferization.to_tensor restrict`（`writable=false`），在不干扰 `indirect_load`/`gather_load`/`custom` 专有接口的前提下统一满足纯 tensor 校验。
2. **有向转发/别名图建模**：
   - 将 tensor 数据流建模为有向边 `Edge{from, to, kind, operand, weight, hard, cut}`（完整覆盖 `scf.for`、`scf.if`、`scf.while`+`scf.condition`、`scope.scope`、`func.call` 摘要与 DPS `outs`）。
   - **硬复用与不可割边**：① 受 `enforcePlanMemoryReuse` 控制的循环/分支复用契约边；② `hivm.hir.custom` 显式同 SSA 值的 `inplace_outs` 边；③ **单用 `tensor.empty()` 边**（`cuttable()` 禁止切割单用 `tensor.empty()`，确保昇腾 `PlanMemory` 静态 UB 槽位下的循环转置必然切在 `scf.yield` 上做 ping-pong 拷贝，而非被无拷贝分配绕过）。
   - **有向条件边（`arith.select`）**：仅添加 `trueVal -> res` 与 `falseVal -> res` 的有向转发边，使兄弟分支之间**无通路**，根治经典并查集的兄弟污染问题。
   - **权重模型（`weight`）**：`bytes(value) * 10^loopDepth`，天然将必需拷贝推向循环外、且优先拷贝较小张量，最小化片上带宽开销。
3. **CEGAR 懒约束主循环（最多 `maxRounds = 16` 轮）**：
   - 初始假设所有非硬边均可就地复用（0 拷贝），且**不急切预克隆多用 `tensor.empty()`**（改为按需惰性切割，避免无冲突顺序复用产生多余 `alloc`）。
   - 每轮扫描当前残余图中所有 `(read, writer)` 对（跳过区域转发 op 如 `scf.yield`/`scf.condition` 与零内存读元数据 `annotation.*`）：
     - 过滤直接 `tensor.empty()` 读操作数（未初始化毒值，无历史数据需保护）；
     - **结构化锚点前向 SSA 判定（`isForwardSSAProducer`）**：`forwardSSAPath` 严格不跨越任何循环回边（支持 `for`/`if`/`while`/`scope`），只要 `writer` 或其不包裹 `readOp` 的结构化祖先支配 `readOp`，即可安全放行循环内外的直连“生产→消费”链条；
     - **纯逐元素同 Op 原地安全（`isInPlaceSafeElementwise`）**：对满足官方 `hivm::detail::isElemwiseNaryOpImpl`、同类型且无 `broadcast`/`transpose` 属性的向量算子，放行同 op `ins` 与 `outs` 原地复用；
     - 同 `func.call` 的 `(readArg, writeArg)` 交由 `checkCalleeArgsRaWConflict` 精确判定；同 `hivm.hir.custom` 的同 SSA 值原地操作数免切；
     - 同 `tensor.insert_slice` 的 `(source, dest)` 若 `isNoOpInsertSlice`（追溯至同一 `extract_slice`，允许穿过“唯一结果别名且内部零拷贝”的 `func.call`、成对 `collapse_shape`/`expand_shape`、绑定 `outs` 的就地 DPS 算子如 `fixpipe`/`vmul`/`store`、以及 `vector.transfer_write`），免切；
     - 其余对交由 `SliceConflictOracle::checkSliceRaWConflict` 验证。
   - 若确认存在真冲突，通过 BFS `shortestPath` 抽取最短有效通路作为**最小冲突核心（Conflict Core / Cut）** 加入约束集。
   - 调用 `solveCuts` 求解**加权最小命中集（Weighted Minimum Hitting Set）**：
     - 参与冲突的可割边数 ≤ `exactEdgeLimit`（默认 25）时，使用**精确分支定界（Branch-and-Bound）** 求全局最优最小权重拷贝集合；
     - 超过上限时无缝退化为**单位收益贪心近似**，保证大算子编译时间可控。
   - **按需零拷贝物化（`materializeCut`）**：对源为未初始化 `tensor.empty()`/`alloc_tensor` 或目标为不读旧值的全覆写 DPS `outs`（通过 `BufferizableOpInterface::bufferizesToMemoryRead` 校验，排除局部写入算子）的割边，仅生成 `copy = false` 的新 `alloc_tensor`（零 `memref.copy`）；其余割边生成精确拷贝（`scope.scope` 预取边严格落在 `scope.return` 之前）。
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

### 3.1 文件总览（核心 Bufferization + 管线接入）

| 文件路径（相对仓库根） | 行数 | 职责 |
|---|---:|---|
| `bishengir/include/bishengir/Dialect/Bufferization/Transforms/SliceConflictOracle.h` | 50 | `SliceConflictOracle` 公共接口、`ConflictResult`、`SliceOracleStats` |
| `bishengir/lib/Dialect/Bufferization/Transforms/SliceConflictOracle.cpp` | 988 | 3 层切片冲突验证 + 跨函数参数 RaW 验证 |
| `bishengir/include/bishengir/Dialect/Bufferization/Transforms/CEGARBufferizeSolver.h` | 41 | `CEGARBufferizeSolver` 选项、统计结构与入口 |
| `bishengir/lib/Dialect/Bufferization/Transforms/CEGARBufferizeSolver.cpp` | 1,274 | `to_tensor` 桥接、混合输入规范化、函数摘要、CEGAR 主求解器、UB 短接与零拷贝物化 |
| `bishengir/include/bishengir/Dialect/Bufferization/Transforms/InterproceduralLayoutInference.h` | 40 | `kBiShengIRBufferLayoutAttrName`、`LayoutInferenceOptions/Stats`、入口 |
| `bishengir/lib/Dialect/Bufferization/Transforms/InterproceduralLayoutInference.cpp` | 579 | 调用 DAG 拓扑推导、`StridedLayoutSpec` 格传输、选择性克隆 |
| `bishengir/lib/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.cpp` | +144 | `FuncOpInterfaceOverwriter`（支持 `StridedLayoutAttr` 与多返回块） |
| `bishengir/lib/Dialect/Bufferization/Transforms/UnifiedCEGARBufferize.cpp` | 231 | `-unified-cegar-bufferize` Pass 驱动、多 return 规范化、自拷贝清除 |
| `bishengir/include/bishengir/Dialect/Bufferization/Transforms/Passes.td` | +34 | `UnifiedCEGARBufferize` Pass TableGen 定义与 10 个 CLI 选项 |
| `bishengir/include/bishengir/Dialect/Bufferization/Transforms/Passes.h` | +3 | `createUnifiedCEGARBufferizePass()` 声明 |
| `bishengir/lib/Dialect/Bufferization/Transforms/CMakeLists.txt` | +13 | 源文件注册与 `MLIRPresburger`、`BiShengIRHIVMDialect` 等库链接 |
| `bishengir/test/Dialect/Bufferization/unified-cegar-bufferize.mlir` | 505 | 17 组端到端 FileCheck 测试（默认 + 紧 UB 双校验） |
| `bishengir/include/bishengir/Tools/bishengir-compile/Options.td` + HIVM Pipelines (6 文件) | +108 | `--enable-unified-cegar-bufferize` 接入全部 4 条 HIVM 管线 + 端到端测试 `hivm-unified-cegar-bufferization-pipeline.mlir` |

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

位置：`bishengir/lib/Dialect/Bufferization/Transforms/CEGARBufferizeSolver.cpp`（1,274 行）

- **数据模型与函数摘要（L33–L186）**：
  - `Edge`（L33）：封装有向别名边及其操作数、权重、硬边标志、切割状态。
  - `CalleeSummary`（L44）与 `summarize`（L107）：在调用图后序遍历中自底向上汇总每个函数的 `argReads`、`argWrites`、`resultAliases`（精确追踪结果可能别名哪些参数，用于跨函数 RaW 建模及 `isNoOpInsertSlice` 门控）。
  - `bytes`（L157）& `weight`（L168）：按元素位宽计算字节数并按循环深度指数加权。
- **`to_tensor` 内部桥接（L187–L308，解决 #549）**：
  - `tracesMemrefWrite`（L187）：沿 memref 使用链穿透 `scf.for`/`scf.if`/`arith.select`/`memref.subview`/`memref.cast` 等，检测 memref 级写操作与多 `to_tensor` 别名（保守返回写暴露，不报错中止）；同时检查跨 memory space 隔离需求。
  - `bridgeToTensor`（L270）：仅对确有冲突写或跨内存空间的 `bufferization.to_tensor` 插入受控缓冲拷贝，避免 `-normalize-to-tensor` 在循环块参数上崩溃。
- **等价视图与同 Op 安全性门控（L309–L410）**：
  - `uniqueInPlaceCallInput`（L318）：仅当被调函数满足 **① 结果唯一别名至参数 `k`、② 所有退出均源自参数 `k`、③ 被调函数内部 CEGAR 零切割（未分配新缓冲）** 三个强前提时，才穿透 `func.call` 还原实参。
  - `isNoOpInsertSlice`（L348）：识别 `extract_slice → [expand_shape / 就地 DPS outs / vector.transfer_write / call @vf] → [collapse_shape] → insert_slice` 写回原完全一致子视图的模式（覆盖 #475 Triton `conv1d_3d` 与 FlashAttention `fixpipe/vmul/store`），放行同 op 自拷贝而不误放转置（Block 4）。
- **构图、前向 SSA 与逐元素安全判定（L411–L765）**：
  - `gatherEdges`（L411）：收集函数内全部转发/别名边（含 `scf.for`、`scf.if`、`scf.while`+`scf.condition`、`arith.select` 有向边、`scope.scope`/`scope.return` 预取边、`func.call` 摘要边、DPS `outs` 边及 `hivm.hir.custom` 不可割 `inplace_outs` 边）。
  - `forwardSSAPath`（L575）：不跨越任何循环回边的前向 SSA 路径追踪（支持 `for`/`if`/`while`/`condition`/`scope`）。
  - `isInPlaceSafeElementwise`（L686）：基于官方 `hivm::detail::isElemwiseNaryOpImpl` 校验纯逐元素同 op 原地安全（同类型且无 `broadcast`/`transpose`）。
  - `isForwardSSAProducer`（L697）：通过“不包裹 `readOp` 的结构化祖先锚点支配”统一放行循环内外的直连生产→消费链条。
  - `shortestPath`（L723）：BFS 提取冲突对之间的最短活跃边路径作为最小割。
- **可割性门控、最小命中集与零拷贝物化（L766–L949）**：
  - `cuttable`（L766）：排除单用 `tensor.empty()` 边（守住昇腾 `PlanMemory` 静态槽位安全）与不可割硬边；允许按需切割多用 `tensor.empty()` 边。
  - `solveCuts`（L773）：≤ `exactEdgeLimit` 边跑精确分支定界，超过则回退加权贪心。
  - `applyShortCircuiting`（L854）：识别局部 `tensor.empty()` 到目的切片的短接机会，按 `ubBudgetBytes` 核算峰值 UB 占用，超预算则插入容量割并回退。
  - `materializeCut`（L903）：对未初始化源及不读旧值的全覆写 DPS `outs` 生成 `copy=false` 新分配（零冗余拷贝）；其余生成精确拷贝（`scope.scope` 预取边留在 `scope.return` 之前）。
- **主驱动、死代码清理与混合输入规范化（L950–L1274）**：
  - `solveFunction`（L950）：单调 CEGAR 主循环（跳过 `scf.condition`、`annotation.*` 元数据、纯逐元素同 op 与 `hivm.hir.custom` 同值 `inplace_outs`；记录 `calleeHasCuts`）。
  - `eraseDeadTensorWrites`（L1155）：不动点清理死 `vector.transfer_write`、死纯 tensor DPS 算子与死 `tensor.empty`。
  - `normalizeMixedTensorDpsInputs`（L1193）：仅对 `hivm.hir.v*` 向量算子的只读 `MemRefType` 输入去重包装只读 `bufferization.to_tensor restrict`。
  - `CEGARBufferizeSolver::run`（L1228）。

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
   ├─► c464f3e  feat(bufferization): 核心 CEGAR-Bufferize Pass、Oracle、Layout 推导与 16 组测试 [PR 核心 1]
   ├─► 94f3b12  build(macos): BishengLlcBridge.cpp 8 行 dlopen 兼容 [仅 macOS 本地，提 Linux PR 时跳过]
   ├─► c9dfdc5  docs(bufferization): 初版设计与交接文档
   ├─► 38bc1f4  feat(hivm): 接入全部 4 条 HIVM 管线 (--enable-unified-cegar-bufferize) 与端到端测试 [PR 核心 2]
   ├─► 7f271b2  docs(bufferization): 补全原始问题 IR 案例、三大盲区与理论总映射图
   ├─► 24da7d6  fix(bufferization): P0-2 死/活混合 memref-input tensor DPS 规范化与 Block 16 [PR 核心 3]
   ├─► 7e2834f  fix(bufferization): 2,659 模块压测硬化（0 回归、0 独有崩溃） [PR 核心 4]
   ├─► 093f2dc  perf(bufferization): 长尾收口（全仓 copy -26.9%、alloc -1.2%） [PR 核心 5]
   └─► 2b19ae3+ docs(bufferization): 文档方法/行号/全量实测数据同步校验
```

> **Linux / 昇腾 950 迁移命令**：按顺序 cherry-pick 5 个纯平台无关代码提交即可（自动剥离 macOS 专用补丁 `94f3b12`）：
> ```bash
> git cherry-pick c464f3e 38bc1f4 24da7d6 7e2834f 093f2dc
> ```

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

   # 运行 17 组 CEGAR-Bufferize 端到端测试（默认 248 KiB 与紧 UB 512 B）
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

   # 运行完整 Ascend 950 HIVM V2 端到端管线（Vectorize + CEGAR Bufferize + PlanMemory + Sync）
   /Users/guoning.huang/code/AscendNPU-IR/build/bin/bishengir-opt \
     --pass-pipeline="builtin.module(hivm-v2-pipeline{target=Ascend950PR_9579 enable-unified-cegar-bufferize=true})" \
     /Users/guoning.huang/code/AscendNPU-IR/bishengir/test/Dialect/HIVM/export-device-v2-pipeline.mlir

   # 运行 20 组原生 ARM64 CPU 差分执行验证与 2,659 模块全仓批量压测
   python3 /Users/guoning.huang/Documents/deepseek-harness/default-workspace/run_cpu_diff_verify.py
   python3 /Users/guoning.huang/Documents/deepseek-harness/default-workspace/run_corpus_stress_test.py

   # 查看单测统计信息（rounds / raw-cuts / capacity-cuts / copies / clones / self-copies-removed）
   /Users/guoning.huang/code/AscendNPU-IR/build/bin/bishengir-opt \
     -split-input-file -unified-cegar-bufferize="print-stats=true" \
     /Users/guoning.huang/code/AscendNPU-IR/bishengir/test/Dialect/Bufferization/bufferize-vf-dynamic-stride.mlir
   ```

### 4.3 `unified-cegar-bufferize.mlir` 全部 17 组测试用例清单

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
| 16 | **#549 (P0-2)** | 死混合 `hivm.hir.vadd` (`@select_read_only_mixed_arm`) 清理 + 活跃混合 `memref` 输入 `@live_mixed_memref_input_vadd` 零拷贝规范化 |

---

## 5. 端到端验证结果与量化对比数据

### 5.1 回归测试汇总
- **Bufferization 回归 7/7 套 `FileCheck` 100% PASS**（零回归）：
  `unified-cegar-bufferize.mlir`（17 组 DEFAULT + TIGHT）、`bufferize-vf-dynamic-stride.mlir`、`bufferize-and-clone-yield-operand.mlir`、`fold-slice-before-bufferize.mlir`、`normailze-toTensorOp.mlir`、`one-shot-buffer-layout.mlir`、`BufferizeSelect.mlir`；全目录 `bishengir/test/Dialect/Bufferization/` 10 个文件全部验证（其中 `normailze-toTensorOp-crash-loop-arg.mlir` 上游 `-normalize-to-tensor` `SIGABRT` `rc=-6`，`-unified-cegar-bufferize` `rc=0` 零分配零拷贝通过）。
- **HIVM 全管线回归 10/10 套（49 RUNs）+ 6/6 真实全管线开启 CEGAR 端到端 100% PASS**：
  含 `hivm-unified-cegar-bufferization-pipeline.mlir`（10 RUNs）及 9 套上游 HIVM 管线测试；开启 `enable-unified-cegar-bufferize=true` 覆盖 `hivm-v2-pipeline`（Ascend 950 MIX & Ascend 960）、`lower-hivm-pipeline`（Ascend 950 RegBase）与 `optimize-hivm-pipeline`（Ascend 910B / 910_9382 Triton MIX）。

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
| `normailze-toTensorOp-crash-loop-arg.mlir` (#549 崩溃) | `0/1` (**SIGABRT**) | **`1/1`**, `0a / 0c` | 修复崩溃 |
| `normailze-toTensorOp.mlir` (#549) | `12/12`, `29a / 1c` | **`12/12`**, **`18a / 0c`** | **100% 通过，-38% alloc，-100% copy** |
| `fold-slice-before-bufferize.mlir` (#518，不开折叠) | `4/4`, `8a / 14c` | `4/4`, **`3a / 3c`** | **-62.5% alloc，-78.6% copy** |
| `bufferize-and-clone-yield-operand.mlir` (36 组) | `36/36`, `112a / 51c` | `36/36`, **`101a / 31c`** | **-9.8% alloc，-39.2% copy** |
| `one-shot-buffer-layout.mlir` | `1/1`, `4a / 1c` | `1/1`, `4a / 1c` | 持平 |
| `BufferizeSelect.mlir` | `1/1`, `1a / 2c` | `1/1`, **`0a / 1c`** | **-100% alloc，-50% copy** |
| `unified-cegar-bufferize.mlir` (17 组综合) | `14/16` (2 失败), `22a / 21c` | **`17/17`**, **`22a / 8c`** (DEFAULT & TIGHT 均通过) | **100% 通过，含死/活混合 DPS 用例** |

### 5.4 Step 1（真实 ARM64 CPU 差分执行验证）& Step 2（2,659 模块全仓批量压测）

1. **Step 1：20 组对抗性内核原生 ARM64 机器码真实执行对拍**（脚本：`/Users/guoning.huang/Documents/deepseek-harness/default-workspace/run_cpu_diff_verify.py`）
   - 流程：`bishengir-opt`（CEGAR 默认 248 KiB & 紧 512 B UB）→ 降级 LLVM Dialect → `mlir-translate --mlir-to-llvmir` → `clang -O1` 编译为原生 ARM64 可执行文件 → 与纯数学真值及 MLIR `one-shot-bufferize="copy-before-write"` 逐元素比对；
   - 覆盖：行序切片循环、**转置真冲突（8×8 & 跨 VF）**、前/后向 stencil（`i+1` / `i-1` / 前缀和）、跨 VF 3D 嵌套循环、`#475` 动态步长 + 选择性克隆与 Triton `conv1d_3d`、`scf.if` 新旧值同时存活、`arith.select` 双臂读写、短接 + UB 割、多 `return` 函数、循环前分叉覆写、`to_tensor`+`memref.store`、2D 重叠滑动窗口；
   - **实测结果**：**20/20 × 2 模式 = 40 个原生 ARM64 二进制 100% 数值一致（最大浮点误差 ≤ `7.7e-6`，0 静默精度错）**。
2. **Step 2：开源仓全量 2,659 个含 `tensor<...>` 模块批量压测**（脚本：`/Users/guoning.huang/Documents/deepseek-harness/default-workspace/run_corpus_stress_test.py`）
   - **公共通过模块（2,491 个）**：
     - `memref.copy`：Master `916` → CEGAR **`670`（`-246`, `-26.9%`）**（238 模块正向省 322 次，仅 67 个长尾模块 +76 次，单模块最大差值 ≤ +3）；
     - `memref.alloc`：Master `5,517` → CEGAR **`5,449`（`-68`, `-1.2%`，alloc 与 copy 双降）**；
     - 总编译耗时：Master `58.97s` → CEGAR **`58.54s`（略快于 Master）**；
   - **CEGAR 通过 / Master 失败**：**41 个**真实模块；
   - **Master 通过 / CEGAR 失败**：**0 / 2,659（零回归）**；
   - **CEGAR 独有崩溃**：**0 / 2,659**（唯一崩溃 `tile-and-bind-sub-block.mlir#55` 为上游 HIVM `bufferizeDestinationStyleOpInterface` 固有缺陷，Master 与 CEGAR 均崩溃）。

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
8. **全仓压测硬化 4 条铁律（Step 2 2,659 模块压测 + 长尾收口修复）**：
   - `normalizeMixedTensorDpsInputs` 必须严格限定在 `hivm.hir.v*` 向量算子上，切勿包装 `hivm.hir.indirect_load` / `gather_load` / `custom` 等自带专有 memref 接口的算子；
   - **多用 `tensor.empty()` 切勿急切预克隆**：急切预克隆会把 FlashAttention 中顺序复用的 `tensor.empty()` 拆成多块独立 `memref.alloc`（导致 `alloc +4%`）；正确做法是保留多用 `tensor.empty()` 由 CEGAR 按需惰性切割，并在 `materializeCut` 中对未初始化源及只写 DPS `outs` 生成 `copy=false` 的零拷贝分配；
   - **昇腾 `PlanMemory` 静态槽位安全铁律**：单用的 `tensor.empty()` 边绝不可作为 CEGAR 的切割边（将其替换为无拷贝 `alloc_tensor` 在静态槽位分配器上无法打破循环自覆写环），必须由 `cuttable()` / `solveCuts` 将割强制落到 `scf.yield` 等真实拷贝边上；同时 `hivm.hir.custom` 显式同 SSA 值的 `inplace_outs` 边标记为不可割；
   - **结构化锚点前向 SSA 判定**：`forwardSSAPath` 必须覆盖 `scf.while`/`scf.condition` 且永不跨任何循环回边，`isForwardSSAProducer` 必须基于“不包裹 `readOp` 的结构化祖先支配”而非粗暴的 `common` 标志，才能同时保证循环内直连链零冗余拷贝与循环回边 RaW 100% 安全。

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

#### ~~[P0-2] 修复 `normailze-toTensorOp.mlir` 第 6 节混合 `memref`/`tensor` Op 边界~~（✅ 已完成）
- **已落地改动**：
  - `bishengir/lib/Dialect/Bufferization/Transforms/CEGARBufferizeSolver.cpp`：
    1. 通用化 `eraseDeadTensorWrites` 为不动点清理：安全擦除结果全为未使用 `TensorType` 且所有 `outs` 均为 `TensorType` 的死 DPS 算子（排除 `hivm.hir.load`/`store`/`copy`）以及随之变死的 `tensor.empty`；
    2. 新增 `normalizeMixedTensorDpsInputs`（位于 `bridgeToTensor` 之后）：对活跃的“只读 `MemRefType` 输入 + 纯 `TensorType` 输出” DPS 算子，按每个 op 去重包装一个只读 `bufferization.to_tensor %mem restrict`（`writable=false`），使其无缝满足 `HIVM` 纯 tensor 接口校验并零拷贝还原回原 memref。
  - `bishengir/test/Dialect/Bufferization/unified-cegar-bufferize.mlir`：新增 Block 16，同时验证死混合 op `@select_read_only_mixed_arm` 与活跃混合 op `@live_mixed_memref_input_vadd`（0 `memref.copy`、0 残留 `tensor.*`）。
- **验证结果**：`normailze-toTensorOp.mlir` 达 **12/12 PASS**（`alloc=18`, `memref.copy=0`），`normailze-toTensorOp-crash-loop-arg.mlir` `rc=0`，7/7 Bufferization + 10/10 HIVM 管线 + 6/6 全管线 CEGAR 端到端全部 PASS。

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
