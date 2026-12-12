# 面向显式片上存储 NPU 的统一精确缓冲化：反例驱动约束求解、切片依赖验证与跨函数布局推导

## 摘要

在基于 MLIR 构建的深度学习编译器中，中端优化通常建立在不可变值语义（SSA `tensor`）之上，而硬件执行依赖显式地址与可变内存语义（`memref`）。将前者降级为后者的缓冲化（Bufferization）过程，需要在不破坏程序语义的前提下决定就地复用、临时拷贝插入以及跨函数边界的内存步长布局。在 GPU 编译器（如 Triton）中，普通张量直接映射到每线程寄存器并交由后端分配，仅在显式使用共享内存时才引入内存描述符，从而规避了通用张量缓冲化问题；然而在华为昇腾（Ascend）等采用显式片上统一缓冲（Unified Buffer, UB）的 NPU 架构上，大多数张量块必须驻留在容量仅 192–312 KiB 的片上存储中，任何冗余分配或拷贝都会直接引发片上容量溢出、破坏双缓冲流水或引入额外搬运与同步开销。

上游 AscendNPU-IR 基于 MLIR 19 的 One-Shot Bufferize 构建，但在面对切片级循环复用、条件选择别名、混合 `memref`/`tensor` 副作用以及跨向量函数（VF）非连续步长布局时，因原生算法采用粗粒度全张量别名、无向等价类与顺序贪心策略，不得不借助 15 个串行语法重写与内联/外提补丁 Pass 维持编译。本文的核心洞察在于：这套补丁链之所以越打越脆，根因在于试图用脆弱的 IR 语法变换去迁就一个视野受限的悲观贪心分析器；而在真实张量算子中，绝大多数就地复用边本就无冲突，真正的写后读（RaW）冲突高度稀疏。基于这一特征，我们将缓冲化彻底解耦为**前置决策求解**与**后置零决策机械降级**两个正交平面，并反转抽象方向——以乐观零拷贝抽象为起点，通过单调反例驱动抽象求精（CEGAR）仅在疑似反例上按需触发三层 Presburger 切片冲突验证，将语义安全、硬件复用契约（`PlanMemory` 与 `inplace_outs`）、SC 2022 式安全数组短接以及目标芯片 UB 容量预算统一纳入同一加权最小命中集约束系统；待冲突通过精准拷贝物化彻底消除后，跨函数非连续步长布局自然退化为一次单调格推导与硬件不变量门控克隆，而上游 `bufferizeModuleOp` 仅作为无决策机械翻译器执行降级。基于上述洞察，我们在零修改上游 LLVM/MLIR 源码的前提下实现了统一模块级 Pass Unified CEGAR-Bufferize（`-unified-cegar-bufferize`）。在开源 AscendNPU-IR 仓库的 2,666 个真实张量模块上的批量评测表明，相比上游 15-Pass 管线，本方法在保持零回归与零独有崩溃的前提下多通过 41 个模块，在 2,498 个公共通过模块上减少 29.6% 的 `memref.copy`（923 降至 650）与 13 次 `memref.alloc`（5,529 降至 5,516），且总编译耗时略有降低（59.15 s 降至 58.73 s）；在 20 组对抗性算子共 40 个原生 ARM64 可执行二进制的差分执行验证中，所有输出均与数学真值及 `copy-before-write` 基线一致（最大浮点误差 $7.7 \times 10^{-6}$）。

---

## 1. 引言

现代张量编译器普遍采用渐进式降级（Progressive Lowering）架构：高层变换（算子融合、循环分块、布局传播）在无副作用的值语义张量（`tensor`）上执行，以简化数据流分析并避免早期内存别名干扰；临近代码生成时，再通过缓冲化（Bufferization）将值语义张量映射为带显式地址和步长的可变缓冲（`memref`）[7, 8, 9]。这一转换本质上是函数式语言编译中经典的聚合更新问题（Aggregate Update Problem）[1] 与拷贝消除问题（Copy Elimination）[2] 在多维张量与异构加速器上的延续：编译器既要尽可能复用已有存储以避免不必要的分配与拷贝，又必须严格证明就地改写不会覆盖后续仍需读取的旧值。

这一问题在不同硬件架构上的紧迫程度存在显著差异。以面向 GPU 的 Triton [6] 为例，其底层依赖 SIMT 线程模型的大容量寄存器堆，普通 SSA `tensor` 携带分布式布局编码并按值展开为每线程私有寄存器结构体，物理寄存器复用与溢出完全由 PTXAS/LLVM 后端接管；只有在流水线多缓冲或跨 Warp 通信必须借道共享内存（Shared Memory）时，编译器才显式构造 `!ttg.memdesc` 与 `ttg.local_alloc`，并通过全局偏移打包与显式屏障（`gpu.barrier`）管理片上空间。换言之，GPU Triton 在 IR 设计层面绕开了“将通用值语义 `tensor` 隐式降级为片上 `memref`”的难题。

相比之下，以昇腾（Ascend 910B/910_93/950/960）为代表的 NPU 架构面向块级向量与矩阵计算，不存在足以常驻整个计算分块的每线程标量寄存器堆，绝大部分中间张量必须落入显式寻址的片上统一缓冲（UB）中。不同代际芯片的片上 UB 容量高度受限：Ascend 910B 与 910_93 仅为 192 KiB，Ascend 950 可用空间为 248 KiB（在 MIX/SIMT 模式下扣除最小 D-Cache 预留后降至 216 KiB），Ascend 310B 为 256 KiB，Ascend 960 为 312 KiB。在这种紧约束下，缓冲化决策的偏差会直接转化为硬件瓶颈：一次多余的 `memref.alloc` 可能迫使下游内存规划器（`PlanMemory`）放弃双缓冲甚至触发 OOM；一次多余的 `memref.copy`（最终降级为 `hivm.hir.copy`）意味着额外的片上带宽消耗与流水同步屏障；而在 Ascend 950 RegBase 编译流中，算子常被划分为多个向量子函数（Vector Function, VF），若函数边界无法精确保留非连续 `strided` 布局，调用点要么被迫插入整块重排拷贝，要么退化为全动态步长而丧失向量指令所需的内轴连续性（`stride = 1`）。

上游 AscendNPU-IR 基于 LLVM/MLIR 19 的 One-Shot Bufferize [9] 构建。然而 One-Shot Bufferize 的分析模型存在三个难以靠局部修补克服的结构性限制：其一，其写后读（RaW）冲突检测以整张张量为别名粒度，且将跨函数调用视为不透明的整张量读写，无法识别循环中互不重叠的子切片访问；其二，它采用无向并查集维护别名等价类并按局部启发式顺序决定是否原地复用，既容易在 `arith.select` 和 `scf.if` 上产生只读兄弟分支污染，又缺乏全局最小拷贝代价模型与片上 UB 容量约束；其三，上游 LLVM 19 的 `bufferization.buffer_layout` 校验仅接受 `AffineMapAttr` 而拒绝 `StridedLayoutAttr`，迫使函数边界在僵化的连续布局（`IdentityLayoutMap`）与丢失静态步长信息的全动态布局（`FullyDynamicLayoutMap`）之间二选一，同时张量级分析完全不可见 `bufferization.to_tensor` 底层 `memref` 上的内存写副作用。

为应对上述限制，上游 AscendNPU-IR 在 `HIVMBufferizationPipeline` 中逐步堆叠了一条包含 15 个串行 Pass 的预处理与后处理链，包括 `FoldSliceIntoScfFor`、`FoldExtractInsertPair`、`CloneTensorEmpty`、`NormalizeToTensorOp`、两轮 `TensorCopyInsertion` 以及针对 VF 的 `InlineFuncToScope` / `OutlineScope` 往返重写。这一演进路径与 Futhark 编译器早期维护脆弱的语法重写 Pass `InPlaceLowering` 的历史高度相似 [10]：每出现一种新的控制流嵌套或切片形态，就需要追加特化的前置匹配规则，Pass 之间的执行顺序高度敏感，不仅维护成本高昂，而且在面对复杂循环块参数或跨调用点异构布局时仍会出现多余拷贝乃至编译崩溃。

### 核心洞察

上述五个表面分散的工程难题（#475 跨 VF 步长布局、#518 循环与跨函数切片伪冲突、#549 `to_tensor` 副作用、`FlipIf` 选择分支污染，以及受限于 UB 容量的 `EmptyTensor` 短接）并非彼此孤立的边角案例，而是同一结构性错配的五种外在表现：**上游管线一直在用局部的 IR 语法改写，去迎合一个悲观粗粒度、无向等价且顺序贪心的缓冲化分析器**。只要分析器本身仍从“整张张量无向合并”出发并按局部顺序单次决断，任何新算子形态都会迅速击穿外围语法补丁。

我们的核心洞察由三个相互耦合的判断构成：

1. **利用“冲突稀疏性”反转抽象方向（乐观抽象 + 反例驱动求精）**：在真实 NPU 与 Triton 算子中，虽然张量数据流图可能相当庞大，但绝大多数就地复用边实际上并不存在真实的写后读冲突；真正需要插入拷贝的冲突边高度稀疏，且多局限于小规模连通分量内。One-Shot Bufferize 走的是“粗粒度悲观合并 → 伪冲突密集 → 靠外围 Pass 手动拆解”的路线；我们反其道而行之，采用反例驱动抽象求精（CEGAR）[4]——初始乐观假定全部可割边（包括合法的数组短接边）均可零拷贝原地复用，只在当前抽象图上实际观测到疑似反例时，才按需调用切片级几何验证器证伪伪冲突，并仅对确证的真冲突抽取最小冲突核心（Minimal Conflict Core）。这种懒求精机制使得 99% 的安全路径在 $O(1)$ 裁剪阶段即被放行，仅在极少数疑似冲突对上动用 Presburger 多面体精确求解，从而在编译速度不降反升的前提下获得切片级精确度与全局最优的拷贝放置位置。
2. **将语义正确性、硬件契约与片上容量统一为同一约束系统**：一旦拷贝放置被表述为有向转发图上的加权最小命中集问题，过去由不同外围 Pass 各自为政处理的异构需求便自然统一为同一求解器内的一等公民——`arith.select` 的非对称转发被建模为有向边以根除兄弟污染；`PlanMemory` 的静态 UB 槽位契约与 `custom`/`custom_macro` 的 `inplace_outs` 绑定被建模为不可割硬边；只读根、`func.return` 旧值与 SC 2022 式的短接反依赖检查被建模为语义割；而不同昇腾芯片（192/216/248/256/312 KiB）的片上 UB 预算则直接表达为容量割。不同目标不再通过隐式的 Pass 排序博弈，而是在同一个单调收敛的代价框架下联合求解。
3. **正交解耦“决策求解平面”与“机械降级平面”**：传统管线中，拷贝决策、布局推导与 IR 降级深度纠缠，导致不得不先跑两轮 `TensorCopyInsertion` 再强行 `InlineFuncToScope` 来推 VF 步长。事实上，一旦前置 CEGAR 求解器通过精准物化 `alloc_tensor` 与安全短接彻底消除了所有冲突，跨函数边界的步长布局便不再受拷贝重排干扰，自然退化为一个纯单调、有界高度的格数据流问题，无需内联即可直接推导并按硬件不变量做有界克隆；当拷贝与布局决策全部固化为显式 IR 与临时属性后，上游 `bufferizeModuleOp` 即退化为一个无决策的机械翻译器。这一解耦不仅彻底取代了 15-Pass 补丁链，也使得整套方案无需改动 `third-party/llvm-project` 的任何一行源码。

基于这一核心洞察，我们在 AscendNPU-IR 中设计并实现了统一精确缓冲化引擎 **Unified CEGAR-Bufferize**（`-unified-cegar-bufferize`），其主要技术贡献如下：

1. **单调 CEGAR 最小割拷贝求解与安全数组短接**：在有向转发与别名图上，以循环深度指数加权的张量字节数为边权，通过 CEGAR 循环按需抽取最小冲突核心并求解加权最小命中集，统一覆盖普通 RaW、只读根保护、`func.return` 旧值存活、硬件复用契约，以及带有 SC 2022 反依赖安全门控与芯片感知 UB 容量割的数组短接 [10]。
2. **三层安全性优先的切片冲突验证器（SliceConflictOracle）**：将互斥控制流/静态盒快速裁剪、归纳变量仿射分离与 MLIR 原生 Presburger `IntegerPolyhedron` 精确空集检测 [3] 串联为按需触发的分层 Oracle，同时支持跨函数实参对几何判定，并对非线性访问与非结构化 CFG 回边循环（`cf.cond_br`）保守回退，严守零静默精度错误底线。
3. **跨函数 `StridedLayout` 格推导与选择性克隆**：在无环调用图上以拓扑序传播有界高度的步长/偏移格，仅当合并不同调用点布局会破坏内轴连续性或静态偏移等硬件不变量时按预算克隆特化函数，并严格保护外部声明函数与显式 `bufferization.buffer_layout` 契约；通过临时属性 `bishengir.buffer_layout` 与外部接口覆盖无侵入地绕过 LLVM 19 的属性限制。
4. **全管线多芯片集成与实证验证**：通过 `--enable-unified-cegar-bufferize` 接入 AscendNPU-IR 全部 4 条 HIVM 管线，依据 HACC 设备规格自动适配 910B/910_93/950/960/310B（含 MIX/SIMT 缓存扣减）的 UB 预算，并在 2,666 个真实仓内张量模块与 20 组 ARM64 原生差分执行内核上完成系统验证。

---

## 2. 背景与动机案例

本节通过三个来自昇腾真实算子与数组语言编译文献的精简 IR 案例，说明现有 One-Shot Bufferize 及其外围补丁链失效的具体机理。

### 2.1 案例一：跨 VF 非连续步长布局与自拷贝残留（Issue #475）

在 Triton `conv1d_3d` 等真实算子的 RegBase 编译流中，调用方常从一个带行对齐填充的缓冲切出子视图并经形状重整后传给向量子函数 `@vf`，返回后再写回原视图位置：

```mlir
%s   = tensor.extract_slice %e[0, 0] [60, 126] [1, 1] : tensor<60x128xf32> to tensor<60x126xf32>
%exp = tensor.expand_shape %s [[0, 1], [2]] : tensor<60x126xf32> into tensor<2x30x126xf32>
%r   = func.call @vf(%exp) : (tensor<2x30x126xf32>) -> tensor<2x30x126xf32>
%col = tensor.collapse_shape %r [[0, 1], [2]] : tensor<2x30x126xf32> into tensor<60x126xf32>
%o   = tensor.insert_slice %col into %e[0, 0] [60, 126] [1, 1] : tensor<60x126xf32> into tensor<60x128xf32>
```

由于底层缓冲行宽为 128 而非 126，`%exp` 的真实内存布局为 `strided<[3840, 128, 1]>`。若直接以 `IdentityLayoutMap` 运行 One-Shot Bufferize，`@vf` 参数被强制设为连续 `memref<2x30x126xf32>`，在开启 BiShengIR A5 强校验时会直接触发 cast 不兼容断言，或被迫在调用前后插入整块重排拷贝。上游补丁链采用 `InlineFuncToScope` 将 `@vf` 临时内联进调用者再通过 `OutlineScope` 外提恢复，虽然绕过了部分单调用点场景，但一方面无法自然扩展到多调用点异构布局（例如一处传入 `offset: 0`、另一处传入动态偏移 `offset: ?`），另一方面由于无法证明 `collapse_shape(@vf(expand_shape(%s)))` 与 `%s` 指向同一片内存，仍在 `tensor.insert_slice` 处残留一次多余的自拷贝。

### 2.2 案例二：切片级伪冲突与转置真冲突的精确区分（Issue #518）

在循环内逐行更新张量（或通过外层循环反复调用逐行处理的 VF）时，原生 One-Shot Bufferize 因无法理解迭代索引几何关系而将所有读、写视为整张量别名冲突：

```mlir
%res = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %init) -> (tensor<8x8xf32>) {
  %row = tensor.extract_slice %acc[%i, 0] [1, 8] [1, 1] : tensor<8x8xf32> to tensor<1x8xf32>
  %upd = hivm.hir.vadd ins(%row, %bias : tensor<1x8xf32>, tensor<1x8xf32>)
                       outs(%empty : tensor<1x8xf32>) -> tensor<1x8xf32>
  %nxt = tensor.insert_slice %upd into %acc[%i, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<8x8xf32>
  scf.yield %nxt : tensor<8x8xf32>
}
```

上例中第 $i$ 次迭代仅读取并覆写第 $i$ 行，不同迭代访问的子空间两两不相交，完全可以零拷贝就地完成。然而只要将读切片改为按列读取 `%col = tensor.extract_slice %acc[0, %i] [8, 1] [1, 1]`（即转置访问），第 $i_w$ 次迭代写入的元素 $(i_w, c)$ 就会覆盖尚未执行的第 $i_r = c > i_w$ 次迭代要读取的列元素，从而构成真实的跨迭代 RaW 冲突，必须保留完整的 `8x8` 缓冲拷贝。任何基于语法模式匹配的启发式重写都难以同时覆盖多维嵌套、跨 VF 实参对以及边界裁剪（`affine.min`）场景，同时保持对转置反例的绝对保守。

### 2.3 案例三：数组短接的反依赖陷阱与 UB 容量边界

受 Futhark 中 Array Short-Circuiting [10] 的启发，当一个局部 `tensor.empty()` 经由目标传递风格（DPS）算子链计算后，通过 `tensor.insert_slice` 写入目的张量 `%dest` 的某个子切片时，将 `tensor.empty()` 直接替换为 `tensor.extract_slice %dest[W]` 可以同时消除临时分配与尾部拷贝。但该变换存在两类必须同时受控的风险：

1. **语义安全风险（反依赖与中间读）**：如 Munksgaard 等人 [10] 在 stencil 示例 `A[1:n-1] = map (\i -> A[i-1] + A[i+1])` 中指出的那样，短接本质上是将原本发生在 `insert_slice` 时刻的写入提前至生产者执行时刻。如果生产者链自身读取了 `%dest`（如 stencil 或间接索引），或者在 `tensor.empty()` 与 `insert_slice` 之间存在对 `%dest` 别名的读取，抑或 `insert_slice` 的动态偏移/步长定义于 `tensor.empty()` 之后，盲目短接会直接导致静默数据损坏或 SSA 支配违规。
2. **片上存储容量风险**：与 GPU 全局显存不同，NPU 片上 UB 空间极小。短接会把大目的张量 `%dest` 的活跃生命期提前至小临时张量的生产点，在 192 KiB 的 910B 或 216 KiB 的 950 MIX 上可能使瞬时活跃缓冲总量超出 UB 上限，导致下游 `PlanMemory` 失败。因此，短接决策必须同时接受依赖安全性门控与目标芯片 UB 容量预算的约束。

---

## 3. 总体架构与解耦原理

遵循“决策求解与机械降级正交分离”的核心洞察，`-unified-cegar-bufferize` 将单模块缓冲化组织为一条不可逆的递进流水：先在前置决策平面上依次解决**冲突与拷贝位置**（此时所有张量都还处于无副作用的 SSA 形式，最便于做全局有向别名、切片几何与 UB 预算联合求解）以及**跨函数步长布局**（此时所有必需拷贝与短接已物化完毕，调用点实参布局确定且不再变动，可直接做单调格传播），最后才交由机械降级平面一次性转为 `memref` 并清除等价视图自拷贝。具体由五个阶段串联完成，全程零修改 `third-party/llvm-project`：

1. **阶段一（CEGAR 拷贝求解与短接，`CEGARBufferizeSolver`）**：先通过带递归副作用校验的不动点清理去除死纯张量写算子，再执行 `to_tensor` 底层 `memref` 写副作用桥接与混合向量 DPS 输入规范化；随后按调用图后序自底向上构建被调函数读/写/结果别名摘要，并逐函数构建有向转发与别名图，在单调 CEGAR 主循环内借助 `SliceConflictOracle` 与目标 UB 预算求解最小权重割集，最终完成安全的短接改写与零拷贝/有拷贝割边物化。
2. **阶段二（跨函数步长布局推导，`InterproceduralLayoutInference`）**：检测调用图无环性后按拓扑序在函数内进行 `StridedLayoutSpec` 格固定点传播，在调用点处以硬件不变量保持为准则聚类并按有界配额执行选择性克隆，将推导结果以临时属性 `bishengir.buffer_layout` 标注在非外部函数参数上。
3. **阶段三（多出口函数规范化）**：将含多个 `func.return` 基本块的函数统一汇合到单一 `^exit` 块，无侵入地满足上游 BiShengIR A5 `OneShotModuleBufferize` 的单返回块门禁。
4. **阶段四（一次性模块缓冲化）**：调用上游 `mlir::bufferization::bufferizeModuleOp`，通过注册在 BiShengIR 中的 `FuncOpInterfaceOverwriter` 消费 `bishengir.buffer_layout`（兼容 `StridedLayoutAttr` 与既有 `bufferization.buffer_layout`）并在函数签名转换完成后立即剥离临时属性。
5. **阶段五（等价视图自拷贝清理）**：在 `dropEquivalentBufferResults` 之后，沿 `memref.cast`、互逆 `collapse_shape(expand_shape)`、`scf.for` 透传迭代参数以及单实参返回调用链回溯规范缓冲视图，擦除源与目的指向同一子视图的 `memref.copy` 及由此变死的 `memref.subview`/`memref.cast`。

在进入阶段一之前，Pass 会依据模块与管线上下文自动解析当前编译目标的片上 UB 预算（当 `ub-budget-bytes` 取默认哨兵 `-1` 时）。解析优先级依次为：显式非负 CLI 参数（`0` 表示关闭预算限制）、模块附加的 HACC `dlti.target_system_spec` 自定义条目、模块 `hacc.target` 查表值、HIVM 管线传入的 `fallback-target` 查表值，以及面向无标注独立测试的默认兜底值 253,952 B（248 KiB）。若目标属于 RegBase 架构且模块内存在 `hivm.vf_mode` 为 `MIX` 或 `SIMT` 的函数，则自动从 UB 总容量中扣除 `MINIMAL_D_CACHE_SIZE`（使 Ascend 950 MIX/SIMT 精确对齐至 216 KiB，Ascend 960 MIX/SIMT 对齐至 280 KiB），从而与下游 `PlanMemory` 的实际可用容量保持一致。

---

## 4. 单调 CEGAR 拷贝求解与安全短接

### 4.1 有向别名与转发图建模

对每个待求解函数 $f$，求解器将张量值与操作数转发关系抽象为带权图 $G = (V, E)$。顶点集 $V$ 为函数内所有带秩张量（`RankedTensorType`）SSA 值；每条边 $e = (u, v, \text{opnd}, w, \text{hard}, \text{dir}, \text{sc}) \in E$ 描述一次潜在的存储别名关系：

- **常规写与转发边**：覆盖 DPS 算子的 `outs` 到结果、`tensor.insert_slice`/`tensor.insert`/`vector.transfer_write` 的目的到结果、`scf.for`/`scf.if`/`scf.while`+`scf.condition`、`scope.scope` 预取区域、`BranchOpInterface`（`cf.br`/`cf.cond_br`）块参数转发，以及按函数摘要建立的 `func.call` 写参到别名结果的边（对于无返回值的写参调用，建立指向该实参自身的写边以允许在调用点插入保护拷贝）。
- **有向选择边（`arith.select`）**：仅添加 `trueVal -> res` 与 `falseVal -> res` 的受控前向边（$\text{dir} = \text{true}$），在最短路径搜索中不允许逆向穿越。由此，`trueVal` 与 `falseVal` 之间不存在连通路径，从模型层面消除了无向并查集在 `FlipIf` 场景中引起的只读兄弟分支污染。
- **硬件与语义不可割边**：受 `enforce-plan-memory-reuse` 控制的循环/分支槽位复用边、由 `hivm.hir.custom` 与 `hivm.hir.custom_macro` 显式 `inplace_outs` 属性绑定的输入输出同值边，以及单用 `tensor.empty()` 边均标记为不可割。禁止切割单用 `tensor.empty()` 是面向昇腾 `PlanMemory` 静态 UB 槽位分配器的关键安全约束：若在循环转置场景中切在单用 `tensor.empty()` 上，无拷贝分配无法打破静态槽位环上的自覆写，必须迫使割集落在 `scf.yield` 等真实拷贝边上完成乒乓缓冲。
- **代价权重模型**：每条边的权重定义为 $w(e) = \text{bytes}(u) \cdot 10^{d(e)}$，其中 $\text{bytes}(u)$ 按张量元素数与位宽估算（动态维度保守计为 1 MiB），$d(e)$ 为操作所在的循环嵌套深度。指数级深度惩罚促使最小割求解器自然将必需拷贝外提至循环之外，并优先拷贝较小张量。

### 4.2 懒约束 CEGAR 主循环与加权最小命中集

求解器以乐观抽象起步：初始假定所有非硬边均处于激活状态（即零拷贝就地复用），且不对多用 `tensor.empty()` 做急切预克隆，以免把 FlashAttention 等算子中顺序复用的临时缓冲拆成多个并发 `memref.alloc`。在每一轮迭代（默认上限 `cegar-max-rounds = 16`）中，求解器收集所有真实内存读操作数集合 $R$（显式跳过零内存读的 `annotation.*` 元数据与纯视图/区域转发算子，但**保留 `func.return`** 以防止函数同时返回旧值与原地修改值时发生静默覆盖），并检测四类冲突约束：

1. **普通写后读冲突**：对每条活跃写边 $e_w$ 与读操作数 $r \in R$，先以快速充分条件过滤安全情形，包括互斥 `scf.if` 分支、无 `broadcast`/`transpose` 属性且类型一致的纯逐元素同 op 原地更新（基于官方 `hivm::detail::isElemwiseNaryOpImpl`）、满足 `isNoOpInsertSlice` 的等价子视图写回（例如穿过零拷贝等价 VF 调用与互逆 `expand_shape`/`collapse_shape` 的 `conv1d_3d`），以及**结构化锚点前向 SSA 判定（`isForwardSSAProducer`）**。后者要求从写边结果到读值存在不跨越任何循环回边或 CFG 环的前向 SSA 路径（包括将 `scf.for` 的 `init_arg` 正确前向连接至 `loop.getResult(i)`），且写者或其不包裹读者的结构化祖先支配读者。未通过上述过滤的冲突对交由 `SliceConflictOracle` 判定；一旦判定为冲突或 `UnknownFallback`，即通过 BFS 抽取最短活跃通路作为最小冲突核心（Conflict Core）$C \subseteq E$ 加入约束集 $\mathcal{C}$。
2. **跨函数实参对冲突**：同一 `func.call` 的读/写实参对跳过局部检查，统一路由给 `SliceConflictOracle::checkCalleeArgsRaWConflict`，结合被调函数内部访问几何关系判定是否存在跨参数 RaW。
3. **只读根保护**：收集函数内所有非 `writable` 的 `bufferization.to_tensor`、显式标注 `bufferization.writable = false` 的入口参数以及 `arith.constant` 张量作为只读根集合 $R_{\text{ro}}$。任何可从 $R_{\text{ro}}$ 沿活跃边到达的写边都必须被切断；而仅被读取的只读根（如混合向量 DPS 输入经 `normalizeMixedTensorDpsInputs` 包装出的只读 `to_tensor`）不会触发任何拷贝。
4. **安全短接与 UB 容量割**：对于候选短接边 $e_{\text{sc}} = (\text{empty}, \text{insert})$，首先要求 `empty` 与 `insert` 位于同一 Region，且 `insert.getDest()` 及其所有动态 `offsets`/`sizes`/`strides` 均支配 `empty`。在每轮 CEGAR 中进一步校验四项 SC 2022 式安全条件：（i）`insert` 自身的目的写边仍保持活跃（即确实原地写回 `dest`）；（ii）`dest` 不可达任何只读根；（iii）除前向消费 `insert` 结果的读和严格位于同一无环基本块中 `empty` 之前的读之外，不存在任何访问 `dest` 别名的读操作（含生产者链自身对 `dest` 的 stencil/间接读），也不存在落在 `[empty, insert]` 区间内的其他写操作或重叠短接；（iv）短接后估算的活跃缓冲峰值 $\text{bytes}(\text{empty}) + \text{bytes}(\text{dest})$ 不超过当前目标芯片的 `ubBudgetBytes`。任一条件不满足即把 $\{e_{\text{sc}}\}$ 作为单位割加入 $\mathcal{C}$。

每一轮收集到新割集后，求解器按连通分量分解图，并对每个分量求解**加权最小命中集（Weighted Minimum Hitting Set）**：寻找可割边子集 $S \subseteq E_{\text{cut}}$，使其与每个冲突核心 $C \in \mathcal{C}$ 交集非空且总权重 $\sum_{e \in S} w(e)$ 最小。当分量内涉及冲突的可割边数不超过 `cegar-exact-edge-limit`（默认 25）时，使用带下界剪枝的精确分支定界（Branch-and-Bound）求全局最优解；超过阈值时平滑退化为单位权重覆盖收益最大的贪心近似。由于每轮至少引入一个未被当前割集命中的新约束且边集有限，求解过程严格单调且必然在有限轮内收敛。

### 4.3 副作用安全的死写清理与零拷贝物化

在构图前，求解器先执行不动点死写清理（`eraseDeadTensorWrites`），以移除无用中间写操作带来的伪冲突。为避免误删包含隐藏副作用的区域算子（例如输出张量未被使用、但循环体内对捕获 `memref` 执行了 `memref.store` 的 `linalg.generic`，或无 `MemoryEffectOpInterface` 的 `hivm.hir.custom_macro`），清理前通过 `isSafeToEraseDeadTensorWrite` 递归遍历算子自身及其所有嵌套区域，仅当不存在任何作用于非 `TensorType` 的 `Write`/`Allocate`/`Free` 效应及未知副作用时才允许擦除。

收敛后，对仍保持活跃的短接边，将 `tensor.empty()` 替换为 `tensor.extract_slice %dest[...]`；对所有被切掉的常规边，调用 `materializeCut` 物化新缓冲：若割边源为未初始化的 `tensor.empty()`/`alloc_tensor`，或目标操作数属于不读取旧值的全覆写 DPS `outs`（通过 `BufferizableOpInterface::bufferizesToMemoryRead` 核验），仅生成 `copy = false` 的 `bufferization.alloc_tensor`，避免生成无意义的 `memref.copy`；对于 `scope.scope` 预取边，严格将拷贝物化在 `scope.return` 之前以维持预取语义。

---

## 5. 三层安全性优先的切片冲突验证器

`SliceConflictOracle` 在 CEGAR 求解期间被按需调用并带有结果记忆化缓存（`memoCache`），针对给定的读写操作数对 $(u_r, u_w)$ 返回三值结果 `NoConflict`、`Conflict` 或 `UnknownFallback`，调用方将后两者统一视为冲突，从而严格满足安全性优先（Soundness-First）原则。

验证器沿三条递增精度层级依次尝试证明无冲突：

- **Tier 0（常数时间几何与控制流裁剪）**：首先判定二者是否位于同一非循环、非 CFG 环包裹的 `scf.if` 互斥分支内；其次在无公共循环且非结构化 CFG 不存在从写基本块到读基本块可达路径（`!canReachViaCFG(writeOp, readOp)`）时，若读严格支配写则返回 `NoConflict`；最后将嵌套切片组合后的静态边界投影到各维闭区间 $[l_d, l_d + (s_d - 1)\cdot t_d]$，若存在任一维度区间无交集则直接证无冲突。
- **Tier 1（归纳变量仿射分离与外层迭代无关性）**：沿 `extract_slice`/`insert_slice`/`vector.transfer_*`/`tensor.extract`/`tensor.insert` 向上追溯至共同根，将偏移表达式解析为相对包围 `scf.for` 归纳变量的仿射线性形式 $c_0 + \sum_k c_k \cdot i_k$（带 64 位整数溢出检查，并识别 `affine.min` 尾块常数上界）。当读写位于同层循环、读先于写且访问盒完全一致，且跨迭代因非零系数彼此分离时返回 `NoConflict`；当读写位于深浅不同的嵌套循环中且共同外层循环维度对应互不相交子空间时，同样在 Tier 1 给出精确证明。
- **Tier 2（MLIR Presburger 精确整数可行性证明）**：对无法由前两层直接判定的仿射访问对（且维度不超过 `maxPresburgerDims = 16`），在 MLIR 原生 `presburger::IntegerPolyhedron` [3] 中构造联合整数约束系统，引入读写两套循环变量 $(\vec{i}_r, \vec{i}_w)$、元素索引 $(\vec{e}_r, \vec{e}_w)$ 以及共享符号循环边界，同时编码迭代域上下界、步长同余约束（$i_k = lb_k + step_k \cdot q_k$）、切片范围 $0 \le e_d < size_d$、访问坐标重合等式 $\text{off}_r(\vec{i}_r) + st_r \cdot e_r = \text{off}_w(\vec{i}_w) + st_w \cdot e_w$ 以及动态执行偏序约束（词典序 $\vec{i}_w \prec \vec{i}_r$，或同迭代且写先于读）。若多面体经 GCD 测试或精确空集检测为空，即严格证明不存在任何动态冲突执行，返回 `NoConflict`；否则返回 `Conflict`。

对于跨函数调用，`checkCalleeArgsRaWConflict` 在被调函数体内收集读形参的所有读操作与写形参的所有写操作，在同源零偏移坐标系下两两复用上述三层验证器。面对非结构化控制流（`cf.cond_br` 构成的基本块环）或未知循环（`scf.while`/`scf.parallel`/`affine.for`），`isInCFGCycle`（在单基本块区域上为 $O(1)$ 快路径）与 `hasUnsupportedRepeat` 会立即触发 `UnknownFallback`，防止将跨回边迭代覆写误判为块内顺序读后写。

---

## 6. 跨函数步长布局推导与选择性克隆

为解决 Issue #475 中跨 VF 边界的动/静态步长推导难题，`InterproceduralLayoutInference` 在模块调用图上执行自顶向下的格数据流分析。

### 6.1 格结构与函数内传输

每个 $r$ 维张量值的布局抽象为元素 $L = (\text{offset}, [s_0, \dots, s_{r-1}], \text{isIdentity}) \in \mathcal{L}$，其中偏移与各维步长取精确常整数或动态值 `?`（`ShapedType::kDynamic`），另设底元素 $\bot$。并运算 $\sqcup$ 逐分量定义：相等常量保持不变，不等常量或任一为 `?` 则提升为 `?`。由于每个分量最多从 $\bot$ 经具体常量上升至 `?` 两次，格高度受限于 $O(r)$，函数内工作表固定点迭代必然快速终止。

传输函数精确刻画了常见视图与控制流算子对步长和偏移的仿射变换，包括 `tensor.extract_slice`（支持降秩切片）、`tensor.expand_shape`、`tensor.collapse_shape`（非连续合并组自动保守提升为 `?`）、`tensor.cast`、`bufferization.to_tensor`、`scf.for`、`scf.if`、`scope.scope` 以及 `arith.select`。

### 6.2 硬件不变量门控聚类、外部 ABI 保护与属性桥接

按调用图拓扑序遍历所有非外部函数（若检测到递归调用环，则安全退出布局推导避免破坏符号）：

- **硬件不变量门控克隆**：收集函数 $g$ 的所有调用点实参签名 $\{S_1, \dots, S_m\}$。尝试将新调用点 $S_j$ 合并入已有聚类签名 $S_c$ 时，计算 $S' = S_c \sqcup S_j$ 并调用 `losesInvariant` 检查合并是否破坏关键硬件不变量（包括最内维连续性 `stride = 1` 退化为 `?`、静态零偏移或静态非零偏移退化为 `?`、以及静态步长退化为 `?`）。若不破坏则直接合并；若破坏且克隆配额未超过 `max-clones-per-func`（默认 4），则新建特化克隆 `@g_layout_k` 并重定向对应 `func.call`，避免无意义的代码膨胀。
- **外部声明与显式布局保护**：对于 `func.isExternal()` 声明，推导过程绝不根据调用点改写其外部 ABI，也不生成克隆；对于任意函数（含内部函数与根函数），只要某参数已显式携带 `bufferization.buffer_layout` 或 `bishengir.buffer_layout`，`stamp` 均原样保留既有契约，不以推导结果覆盖。
- **绕过 LLVM 19 属性校验**：由于上游 LLVM 19 的 `BufferizationDialect::verifyRegionArgAttribute` 仅允许 `bufferization.buffer_layout` 携带 `AffineMapAttr`，我们在推导阶段将包含 `StridedLayoutAttr` 的结果写入自定义临时属性 `bishengir.buffer_layout`。在阶段四中，通过 `RegisterOpInterfaceOverride` 挂载的 `FuncOpInterfaceOverwriter` 在 `getBufferType` 与 `bufferize` 阶段优先读取 `bishengir.buffer_layout`（不存在时回退至 `bufferization.buffer_layout`），并在改写完函数签名与所有 `func.return` 后立即删除该临时属性，保证输出 IR 零残留且完整通过 MLIR Verifier。

---

## 7. 工程实现与管线集成

全部核心实现位于 `bishengir/lib/Dialect/Bufferization/Transforms/` 及其对应头文件目录下，合计约 3,900 行 C++ 代码：
- `CEGARBufferizeSolver.{h,cpp}`：死写清理、`to_tensor` 桥接、混合向量 DPS 输入规范化、函数摘要、有向图构建、CEGAR 最小割求解、安全短接与零拷贝物化；
- `SliceConflictOracle.{h,cpp}`：三层切片冲突验证、Presburger 多面体构造、CFG 环/可达性检测与跨函数实参 RaW 检查；
- `InterproceduralLayoutInference.{h,cpp}` 与 `FuncBufferizableOpInterfaceImpl.cpp`：跨函数步长布局格推导、选择性克隆与外部接口覆盖；
- `UnifiedCEGARBufferize.cpp`、`Passes.{h,td}`：五阶段驱动、HACC 多芯片 UB 自动解析、多返回块规范化与等价视图自拷贝清理。

在管线集成层面，我们在 `bishengir-compile`（`Options.td`、`PassPipeline.cpp`、`PassPipelineV2.cpp`）和 HIVM 管线（`HIVMBufferizationPipeline.{h,cpp}`、`HIVMPipelines.cpp`、`HIVMV2Pipelines.cpp`）中新增布尔开关 `--enable-unified-cegar-bufferize`（默认 `false`，保持上游默认行为不变）。开启后，`bufferizationPipelineBase` 直接以单一 `UnifiedCEGARBufferize` 替代原有的 15-Pass 序列，并将管线目标芯片 `target` 作为 `fallback-target` 传入，从而在 Ascend 910B/910_93（membase）与 Ascend 950/960（RegBase V1/V2）上均无需额外手工调参即可生效。

---

## 8. 实验评估

### 8.1 实验环境与评测方法

全部评测在基于上游 AscendNPU-IR `master`（`0803b0e`）与锁定 LLVM 19.1.7（`89964933`）构建的 `Release + Assertions` 版本 `bishengir-opt` 上完成，包含四个互补维度：

1. **全仓真实模块批量压测**：自动扫描仓库内全部含 `tensor<...>` 类型的测试文件，拆分出 **2,666 个独立模块**，分别对比上游 Master 15-Pass 管线与 `-unified-cegar-bufferize` 的通过率、崩溃率、`memref.alloc` 数、`memref.copy` 数、`hivm.hir.copy` 数与总编译时间。
2. **上游经典回归套件定向对照**：涵盖 Issue #475（`bufferize-vf-dynamic-stride.mlir`，含真实 Triton `conv1d_3d`）、Issue #518（`fold-slice-before-bufferize.mlir`）、Issue #549（`normailze-toTensorOp.mlir` 及其崩溃用例 `normailze-toTensorOp-crash-loop-arg.mlir`）、`bufferize-and-clone-yield-operand.mlir`、`one-shot-buffer-layout.mlir`、`BufferizeSelect.mlir`、`custom-op-bufferize-inplace.mlir`，以及新增的 24 组对抗性单测（`unified-cegar-bufferize.mlir` Block 0–23）与多芯片管线/UB 测试（`hivm-unified-cegar-bufferization-pipeline.mlir`）。
3. **原生机器码差分执行验证**：构建 20 组涵盖行序循环、8×8 与跨 VF 转置冲突、前/后向 stencil 与前缀和、3D 跨 VF 嵌套、动态 stride 克隆、`conv1d_3d`、`scf.if` 新旧值共存、`arith.select` 双臂读写、UB 短接割、多出口函数、`to_tensor`+`memref.store` 及二维重叠滑窗的对抗性算子，分别在默认 248 KiB 与紧 512 B 两种 UB 预算下经 `bishengir-opt` 缓冲化、降至 LLVM IR 并用 `clang -O1` 编译为 40 个原生 ARM64 可执行文件，逐元素与纯数学参考解及 MLIR `one-shot-bufferize="copy-before-write"` 金标准比对。
4. **端到端 HIVM 全管线验证**：在 Ascend 950 MIX、Ascend 950 RegBase、Ascend 960、Ascend 910B 及 Ascend 910_9382 Triton MIX 上开启 `enable-unified-cegar-bufferize=true` 跑通完整下游降级（含 `PlanMemory` 与同步求解）。

### 8.2 全仓 2,666 模块批量对比

| 指标 | 上游 Master（15-Pass 管线） | Unified CEGAR-Bufferize | 变化 |
|---|---:|---:|---:|
| 公共通过模块数 | 2,498 | 2,498 | — |
| 独有通过模块数 | 0 | **41** | +41 |
| 对方通过而己方失败（回归数） | 41 | **0** | **0 回归** |
| 独有崩溃数 | 0 | **0** | 0 独有崩溃 |
| 公共模块 `memref.copy` 总数 | 923 | **650** | **-273（-29.6%）** |
| 公共模块 `memref.alloc` 总数 | 5,529 | **5,516** | **-13（-0.2%）** |
| 公共模块 `hivm.hir.copy` 总数 | 187 | 187 | 0 |
| 总编译耗时 | 59.15 s | **58.73 s** | -0.42 s（-0.7%） |

全仓 2,666 个模块中，CEGAR 在未引入任何 Master 回归（Master 通过而 CEGAR 失败 = 0）的前提下多编译通过 41 个真实模块，在公共通过模块上实现 `memref.copy` 与 `memref.alloc` 双降，尤其是 `memref.copy` 净省 273 次（降幅 29.6%），且单 Pass 求解与 Presburger 验证的综合编译时间反而略低于原 15-Pass 串行管线。唯一一次断言中止发生在 `tile-and-bind-sub-block.mlir#55`（含零 DPS `outs` 的标量返回 `hivm.hir.custom`），其根因位于未改动的上游 `HIVM/Transforms/BufferizableOpInterfaceImpl.cpp:86`，Master 与 CEGAR 均会触发。

### 8.3 定向套件、跨芯片 UB 与数值正确性

在代表性上游问题套件上，本方法在无需 `InlineFuncToScope`/`OutlineScope`、`FoldSliceIntoScfFor` 和 `-normalize-to-tensor` 的情况下取得了显著收益：
- **Issue #475（`bufferize-vf-dynamic-stride.mlir`，8 节含 Triton `conv1d_3d`）**：总分配/拷贝由 Master 的 `9 alloc / 8 copy`（127.4 ms）降至 **`9 alloc / 2 copy`**（117.5 ms，拷贝减少 75%），所有动/静态 `strided` 签名推导准确，且仅在异构调用点触发 1 次选择性克隆；
- **Issue #549（`normailze-toTensorOp.mlir` 及崩溃用例）**：`normailze-toTensorOp.mlir` 12/12 通过且由 `29 alloc / 1 copy` 降至 **`18 alloc / 0 copy`**（alloc 减少 38%）；`normailze-toTensorOp-crash-loop-arg.mlir` 上游触发 `SIGABRT`，本方法以 `0 alloc / 0 copy` 正常通过；
- **Issue #518（`fold-slice-before-bufferize.mlir`）**：不开前置切片折叠时由 `8 alloc / 14 copy` 降至 **`3 alloc / 3 copy`**；
- **多芯片 910B3 实测与安全边界**：在原生 Ascend 910B3 分支融合用例 `insert-fixpipe-mix-if-normalized-mmad.mlir` 中，`alloc / hivm.hir.copy` 由 `4 / 1` 降至 **`2 / 0`**；在新增的 208 KiB 峰值短接测试中，同一份 IR 在 `target=Ascend910B3`（192 KiB 自动预算）下自动拒绝短接保留独立缓冲，在 `target=Ascend950PR_9579`（248 KiB 自动预算）下则放行短接消除额外分配；在 `Arith/BufferizeSelect.mlir` 中，修复 `func.return` 旧值读追踪后输出与上游金标准一致的 `1 alloc / 2 copy`（此前错误跳过 `func.return` 虽曾报出 `0 alloc / 1 copy`，实为静默覆写原输入参数 `%a` 的缺陷）。

在回归与正确性方面，全部 **12/12** 套核心 Lit 测试（含 `Bufferization/` 下全部 10 个套件、`hivm-unified-cegar-bufferization-pipeline.mlir` 及 `Arith/BufferizeSelect.mlir`）、`unified-cegar-bufferize.mlir` 全部 **24/24** 组 Block（含 7 项安全守卫与 SC 2022 stencil/中间读反例）、`custom-op-bufferize-inplace.mlir` 全套用例以及 **20/20** 组原生 ARM64 差分执行（40 个二进制，最大误差 $7.7 \times 10^{-6}$）均 100% 通过。

### 8.4 局限性与有效性威胁

当前实现仍存在四项明确的边界条件与后续演进空间：
1. **动态形状下的 UB 容量估算偏保守**：当张量包含动态维度时，`bytes()` 统一按 1 MiB 保守估算，可能使部分动态形状算子错失安全短接机会；后续可接入 MLIR `ValueBoundsConstraintSet` 获取符号维度上界。
2. **尚未在昇腾 950/910 实机上采集硬件 Cycle**：本文已通过静态 IR 指标、下游 `PlanMemory`/同步全管线编译及 ARM64 原生机器码差分执行验证了正确性与 alloc/copy 收益，但端到端 NPU 实机 UB 峰值、带宽利用率与 Kernel Cycle 仍有待在目标 Triton 算子仓上实测。
3. **存储层级权重尚未差异化**：当前边权仅区分张量大小与循环深度，尚未按 `#hivm.address_space<gm/l1/l0/ub>` 区分片外搬运与片上拷贝的带宽代价差异。
4. **递归调用图与带置换映射的向量访存**：布局推导目前要求调用图无环，遇递归环会返回失败而非对强连通分量（SCC）保守降级为动态步长；`SliceConflictOracle` 对含非平凡 permutation map 的 `vector.transfer` 亦保守回退为 `UnknownFallback`。

---

## 9. 相关工作

**函数式数组拷贝消除与就地更新**：在纯值语义数组语言中消除冗余拷贝的历史可追溯至 Hudak 与 Bloss [1] 提出的聚合更新分析以及 Gopinath 与 Hennessy [2] 的拷贝消除框架。Futhark [5] 引入唯一性类型（Uniqueness Types）在语言层显式支持就地更新，Munksgaard 等人 [10] 进一步在 Futhark 的显式内存 IR（`GPUMem`）上提出 **Array Short-Circuiting**，结合索引函数（LMAD）与 Z3/符号代数重叠判定，将临时数组直接重定向写入目标切片，并以此取代了维护长达八年的局部语法重写 Pass `InPlaceLowering`。本文的短接安全门控与替代 15-Pass 补丁链的设计思想与 [10] 一脉相承，但面向昇腾 NPU 进一步扩展了显式片上 UB 容量割、跨函数边界步长推导与选择性克隆，并将短接统一纳入带循环深度权重的全局 CEGAR 最小割框架。

**MLIR 缓冲化与张量代码生成**：MLIR [7] 与结构化张量代码生成框架 [8] 将目标传递风格（DPS）与 One-Shot Bufferize [9] 确立为值语义向内存语义降级的标准方案。One-Shot Bufferize 通过全张量别名集合与贪心顺序分析保证了通用性，但在切片级循环依赖、条件选择有向别名、`to_tensor` 底层内存写以及非连续 `StridedLayoutAttr` 函数边界上存在明显盲区。本文未对上游 LLVM/MLIR 缓冲化源码做侵入式修改，而是以可插拔的前置约束求解与外部接口覆盖方式补齐了上述能力。

**多面体依赖分析与 CEGAR**：精确仿射数组依赖判定源于 Pugh 的 Omega Test [3] 及其在 MLIR Presburger 库中的现代实现；反例驱动抽象求精（CEGAR）[4] 最初用于模型检验，近年来亦被用于编译器优化中的懒约束求解。我们将 Presburger 精确判定封装为三层按需触发的 Oracle 嵌入单调 CEGAR 循环，使绝大多数简单场景在 $O(1)$ Tier 0/1 即可裁剪，仅在复杂仿射切片上调用多面体求解器，从而在保证精确度的同时维持了优于 15-Pass 管线的编译速度。

**GPU 分块编译器（Triton）**：Triton [6] 将块级 SSA 张量分布于 GPU 线程寄存器，并仅对显式片上共享内存使用 `!ttg.memdesc`、线性布局（`LinearLayout`）消除与事后偏移打包（`AllocationAnalysis` + `MembarAnalysis`）。这一设计充分利用了 GPU SIMT 寄存器模型，但无法直接套用于缺少每线程大寄存器堆且依赖显式 UB 与跨 VF 非连续切片的 NPU Vector/Cube 主干；不过 Triton 昇腾分支在超容时将暂存溢出至片外全局内存的策略，为本文未来扩展多存储层级代价模型提供了有益参考。

---

## 10. 结语

针对昇腾 NPU 显式片上 UB 架构下 MLIR One-Shot Bufferize 面临的切片级伪冲突、无向别名污染、硬件容量失明与跨函数步长布局受限问题，本文提出了零侵入 LLVM 上游的统一精确缓冲化引擎 Unified CEGAR-Bufferize。通过在单一模块级 Pass 内协同集成单调 CEGAR 最小割求解、三层安全性优先的 Presburger 切片冲突验证、带反依赖门控与芯片感知 UB 容量约束的数组短接，以及跨函数 `StridedLayout` 格推导与选择性克隆，本方法替代了上游 15-Pass 补丁链，在 2,666 个真实张量模块上实现了 0 回归、0 独有崩溃与 29.6% 的 `memref.copy` 净削减，并通过了 40 个原生 ARM64 二进制的差分精度验证。下一阶段工作将聚焦于昇腾 950 实机及目标 Triton 算子仓的端到端 UB 与 Cycle 实测验收，并进一步引入符号维度 UB 上界与多存储层级带宽权重模型。

---

## 参考文献

[1] Paul Hudak and Adrienne Bloss. 1985. The Aggregate Update Problem in Functional Programming Systems. In *Proceedings of the 12th ACM SIGACT-SIGPLAN Symposium on Principles of Programming Languages (POPL '85)*. 300–314. https://doi.org/10.1145/318593.318660

[2] K. Gopinath and John L. Hennessy. 1989. Copy Elimination in Functional Languages. In *Proceedings of the 16th ACM SIGPLAN-SIGACT Symposium on Principles of Programming Languages (POPL '89)*. 303–314.

[3] William Pugh. 1992. A Practical Algorithm for Exact Array Dependence Analysis. *Communications of the ACM* 35, 8 (1992), 102–114.

[4] Edmund Clarke, Orna Grumberg, Somesh Jha, Yuan Lu, and Helmut Veith. 2000. Counterexample-Guided Abstraction Refinement. In *Proceedings of the 12th International Conference on Computer Aided Verification (CAV '00)*. 154–169.

[5] Troels Henriksen, Niels G. W. Serup, Martin Elsman, Fritz Henglein, and Cosmin E. Oancea. 2017. Futhark: Purely Functional GPU-Programming with Nested Parallelism and In-Place Array Updates. In *Proceedings of the 38th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI '17)*. 556–571.

[6] Philippe Tillet, H. T. Kung, and David Cox. 2019. Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations. In *Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL '19)*. 10–19.

[7] Chris Lattner, Mehdi Amini, Uday Bondhugula, Albert Cohen, Andy Davis, Jacques Pienaar, River Riddle, Tatiana Shpeisman, Nicolas Vasilache, and Oleksandr Zinenko. 2021. MLIR: Scaling Compiler Infrastructure for Domain Specific Computation. In *Proceedings of the 2021 IEEE/ACM International Symposium on Code Generation and Optimization (CGO '21)*. 2–14.

[8] Nicolas Vasilache, Oleksandr Zinenko, Aart J. C. Bik, Mahesh Ravishankar, Thomas Raoux, Alexander Belyaev, Matthias Springer, Tobias Gysi, Diego Caballero, Stephan Herhut, Stella Laurenzo, and Albert Cohen. 2022. Composable and Modular Code Generation in MLIR: A Structured and Retargetable Approach to Tensor Compiler Construction. *arXiv:2202.03293*. https://arxiv.org/abs/2202.03293

[9] Matthias Springer. 2022. One-Shot Bufferization in MLIR. *MLIR Open Design Meeting* (Jan. 2022). https://mlir.llvm.org/OpenMeetings/2022-01-13-One-Shot-Bufferization.pdf

[10] Philip Munksgaard, Troels Henriksen, Ponnuswamy Sadayappan, and Cosmin E. Oancea. 2022. Memory Optimizations in an Array Language. In *Proceedings of the International Conference on High Performance Computing, Networking, Storage and Analysis (SC '22)*. https://futhark-lang.org/publications/sc22-mem.pdf
