//===- InterproceduralLayoutInference.cpp -------------------------------===//
#include "bishengir/Dialect/Bufferization/Transforms/InterproceduralLayoutInference.h"

#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include <optional>
#include <string>

using namespace mlir;

namespace bishengir::bufferization {
namespace {

constexpr int64_t dyn = ShapedType::kDynamic;

struct StridedLayoutSpec {
  int64_t offset = dyn;
  SmallVector<int64_t> strides; // Rank is strides.size().
  bool isIdentity = false;
  bool operator==(const StridedLayoutSpec &rhs) const {
    return offset == rhs.offset && strides == rhs.strides &&
           isIdentity == rhs.isIdentity;
  }
};
using Layout = StridedLayoutSpec;
using Signature = SmallVector<std::optional<Layout>>;
using LayoutMap = DenseMap<Value, Layout>;

static int64_t product(int64_t a, int64_t b) {
  if (a == 0 || b == 0)
    return 0;
  if (a == dyn || b == dyn)
    return dyn;
  int64_t result;
  return __builtin_mul_overflow(a, b, &result) ? dyn : result;
}
static int64_t sum(int64_t a, int64_t b) {
  if (a == dyn || b == dyn)
    return dyn;
  int64_t result;
  return __builtin_add_overflow(a, b, &result) ? dyn : result;
}

static std::optional<Layout> unknown(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor)
    return std::nullopt;
  return Layout{dyn, SmallVector<int64_t>(tensor.getRank(), dyn)};
}

static std::optional<Layout> identity(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor)
    return std::nullopt;
  Layout l;
  l.offset = 0;
  l.isIdentity = true;
  l.strides.resize(tensor.getRank());
  int64_t next = 1;
  for (int64_t i = tensor.getRank(); i-- > 0;) {
    l.strides[i] = next;
    next = product(next, tensor.getDimSize(i));
  }
  return l;
}

static std::optional<Layout> memrefLayout(Type type) {
  auto memref = dyn_cast<MemRefType>(type);
  if (!memref)
    return std::nullopt;
  Layout l;
  if (failed(getStridesAndOffset(memref, l.strides, l.offset)))
    return unknown(
        RankedTensorType::get(memref.getShape(), memref.getElementType()));
  if (auto affine = dyn_cast<AffineMapAttr>(memref.getLayout()))
    l.isIdentity = affine.getValue().isIdentity();
  return l;
}

static std::optional<Layout> attributeLayout(Attribute attr, Type tensorType) {
  auto tensor = dyn_cast<RankedTensorType>(tensorType);
  if (!tensor || !attr)
    return std::nullopt;
  auto layout = dyn_cast<MemRefLayoutAttrInterface>(attr);
  if (!layout)
    return std::nullopt;
  // Normalize affine maps and strided attributes using the same MLIR routine.
  auto memref =
      MemRefType::get(tensor.getShape(), tensor.getElementType(), layout);
  return memrefLayout(memref);
}

static Layout join(const Layout &a, const Layout &b) {
  if (a.strides.size() != b.strides.size())
    return a;
  Layout result;
  result.offset = a.offset == b.offset ? a.offset : dyn;
  result.isIdentity = a.isIdentity && b.isIdentity;
  for (auto [x, y] : llvm::zip(a.strides, b.strides))
    result.strides.push_back(x == y ? x : dyn);
  return result;
}

static Layout valueLayout(Value value, const LayoutMap &layouts) {
  auto it = layouts.find(value);
  if (it != layouts.end())
    return it->second;
  return *unknown(value.getType());
}

static bool update(Value value, const Layout &layout, LayoutMap &layouts) {
  if (!isa<RankedTensorType>(value.getType()))
    return false;
  auto it = layouts.find(value);
  if (it != layouts.end() && it->second == layout)
    return false;
  layouts[value] = layout;
  return true;
}

static Layout extractSlice(tensor::ExtractSliceOp op,
                           const LayoutMap &layouts) {
  Layout source = valueLayout(op.getSource(), layouts);
  auto offsets = op.getMixedOffsets();
  auto strides = op.getMixedStrides();
  auto dropped = op.getDroppedDims();
  auto sizes = op.getMixedSizes();
  auto sourceType = op.getSourceType();
  Layout result;
  result.offset = source.offset;
  result.isIdentity = source.isIdentity;
  for (unsigned i = 0; i < source.strides.size(); ++i) {
    auto offset = getConstantIntValue(offsets[i]);
    auto size = getConstantIntValue(sizes[i]);
    auto sliceStride = getConstantIntValue(strides[i]);
    if (!offset || *offset != 0 || !size || sourceType.isDynamicDim(i) ||
        *size != sourceType.getDimSize(i) || !sliceStride || *sliceStride != 1)
      result.isIdentity = false;
    result.offset =
        sum(result.offset, product(source.strides[i], offset.value_or(dyn)));
    if (!dropped.test(i)) {
      auto stride = getConstantIntValue(strides[i]);
      result.strides.push_back(
          product(source.strides[i], stride.value_or(dyn)));
    }
  }
  return result;
}

static Layout expand(tensor::ExpandShapeOp op, const LayoutMap &layouts) {
  Layout source = valueLayout(op.getSrc(), layouts);
  auto resultType = cast<RankedTensorType>(op.getResult().getType());
  if (source.isIdentity)
    return *identity(resultType);
  Layout result{source.offset, SmallVector<int64_t>(resultType.getRank(), dyn),
                source.isIdentity};
  for (auto [groupIndex, group] :
       llvm::enumerate(op.getReassociationIndices())) {
    if (group.empty())
      continue;
    result.strides[group.back()] = source.strides[groupIndex];
    for (int64_t pos = static_cast<int64_t>(group.size()) - 2; pos >= 0;
         --pos) {
      unsigned index = group[pos];
      unsigned next = group[pos + 1];
      result.strides[index] =
          product(result.strides[next], resultType.getDimSize(next));
    }
  }
  return result;
}

static Layout collapse(tensor::CollapseShapeOp op, const LayoutMap &layouts) {
  Layout source = valueLayout(op.getSrc(), layouts);
  if (source.isIdentity)
    return *identity(op.getResult().getType());
  Layout result;
  result.offset = source.offset;
  result.isIdentity = source.isIdentity;
  auto sourceType = cast<RankedTensorType>(op.getSrc().getType());
  for (const auto &group : op.getReassociationIndices()) {
    if (group.empty())
      continue;
    int64_t stride = source.strides[group.back()];
    // A collapse is a strided view only if its dimensions are contiguous.
    // Keep the offset, but use an unknown stride for non-contiguous groups.
    for (unsigned pos = 0; pos + 1 < group.size(); ++pos) {
      unsigned first = group[pos], next = group[pos + 1];
      int64_t expected =
          product(source.strides[next], sourceType.getDimSize(next));
      if (expected == dyn || source.strides[first] != expected)
        stride = dyn;
    }
    result.strides.push_back(stride);
  }
  return result;
}

static bool transfer(Operation *operation, LayoutMap &layouts,
                     const DenseMap<Operation *, Signature> &returns) {
  bool changed = false;
  auto assign = [&](Value result, std::optional<Layout> layout) {
    if (layout)
      changed |= update(result, *layout, layouts);
  };
  if (auto op = dyn_cast<tensor::EmptyOp>(operation)) {
    assign(op.getResult(), identity(op.getResult().getType()));
  } else if (auto op = dyn_cast<arith::ConstantOp>(operation)) {
    assign(op.getResult(), identity(op.getResult().getType()));
  } else if (auto op =
                 dyn_cast<mlir::bufferization::AllocTensorOp>(operation)) {
    assign(op.getResult(), identity(op.getResult().getType()));
  } else if (auto op = dyn_cast<mlir::bufferization::ToTensorOp>(operation)) {
    assign(op.getResult(), memrefLayout(op.getMemref().getType()));
  } else if (auto op = dyn_cast<tensor::ExtractSliceOp>(operation)) {
    assign(op.getResult(), extractSlice(op, layouts));
  } else if (auto op = dyn_cast<tensor::ExpandShapeOp>(operation)) {
    assign(op.getResult(), expand(op, layouts));
  } else if (auto op = dyn_cast<tensor::CollapseShapeOp>(operation)) {
    assign(op.getResult(), collapse(op, layouts));
  } else if (auto op = dyn_cast<tensor::CastOp>(operation)) {
    if (isa<RankedTensorType>(op.getSource().getType()) &&
        isa<RankedTensorType>(op.getResult().getType()))
      assign(op.getResult(), valueLayout(op.getSource(), layouts));
  } else if (auto op = dyn_cast<tensor::InsertSliceOp>(operation)) {
    assign(op.getResult(), valueLayout(op.getDest(), layouts));
  } else if (auto op = dyn_cast<arith::SelectOp>(operation)) {
    if (isa<RankedTensorType>(op.getResult().getType()))
      assign(op.getResult(), join(valueLayout(op.getTrueValue(), layouts),
                                  valueLayout(op.getFalseValue(), layouts)));
  } else if (auto op = dyn_cast<scf::ForOp>(operation)) {
    auto yield = cast<scf::YieldOp>(op.getBody()->getTerminator());
    for (auto [index, init] : llvm::enumerate(op.getInitArgs())) {
      if (!isa<RankedTensorType>(init.getType()))
        continue;
      Layout layout = valueLayout(init, layouts);
      if (auto yielded = layouts.find(yield.getOperand(index));
          yielded != layouts.end())
        layout = join(layout, yielded->second);
      assign(op.getRegionIterArgs()[index], layout);
      assign(op.getResult(index), layout);
    }
  } else if (auto op = dyn_cast<scf::IfOp>(operation)) {
    if (op.getThenRegion().empty() || op.getElseRegion().empty())
      return changed;
    auto thenYield =
        cast<scf::YieldOp>(op.getThenRegion().front().getTerminator());
    auto elseYield =
        cast<scf::YieldOp>(op.getElseRegion().front().getTerminator());
    for (unsigned i = 0; i < op->getNumResults(); ++i)
      if (isa<RankedTensorType>(op.getResult(i).getType()))
        assign(op.getResult(i),
               join(valueLayout(thenYield.getOperand(i), layouts),
                    valueLayout(elseYield.getOperand(i), layouts)));
  } else if (auto op = dyn_cast<scope::ScopeOp>(operation)) {
    auto returned =
        cast<scope::ReturnOp>(op.getRegion().front().getTerminator());
    for (unsigned i = 0; i < op->getNumResults(); ++i)
      if (isa<RankedTensorType>(op.getResult(i).getType()))
        assign(op.getResult(i), valueLayout(returned.getOperand(i), layouts));
  } else if (auto op = dyn_cast<func::CallOp>(operation)) {
    if (auto function = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
            op, op.getCalleeAttr())) {
      auto it = returns.find(function.getOperation());
      if (it != returns.end())
        for (unsigned i = 0; i < op->getNumResults(); ++i)
          if (i < it->second.size())
            assign(op.getResult(i), it->second[i]);
    }
  } else if (auto op = dyn_cast<DestinationStyleOpInterface>(operation)) {
    for (unsigned i = 0; i < operation->getNumResults() &&
                         i < static_cast<unsigned>(op.getNumDpsInits());
         ++i) {
      Value result = operation->getResult(i);
      if (isa<RankedTensorType>(result.getType()))
        assign(result,
               valueLayout(op.getTiedOpOperand(cast<OpResult>(result))->get(),
                           layouts));
    }
  }
  return changed;
}

static LayoutMap analyze(func::FuncOp func,
                         const DenseMap<Operation *, Signature> &returns) {
  LayoutMap layouts;
  for (auto [index, arg] : llvm::enumerate(func.getArguments())) {
    if (!isa<RankedTensorType>(arg.getType()))
      continue;
    Attribute attr = func.getArgAttr(index, kBiShengIRBufferLayoutAttrName);
    if (!attr)
      attr = func.getArgAttr(
          index,
          mlir::bufferization::BufferizationDialect::kBufferLayoutAttrName);
    update(
        arg,
        attributeLayout(attr, arg.getType()).value_or(*unknown(arg.getType())),
        layouts);
  }
  // Process all blocks, including nested regions and blocks after the entry.
  // Loop yields need a fixed point: the initial loop value cannot characterize
  // the carried tensor until the body has been analyzed.
  for (unsigned round = 0; round < 32; ++round) {
    bool changed = false;
    // Forward tensor layouts through CFG block arguments, joining incoming
    // branch operands at control-flow merges (including backedges).
    for (Block &block : func.getBody()) {
      if (&block == &func.getBody().front())
        continue;
      for (BlockArgument argument : block.getArguments()) {
        if (!isa<RankedTensorType>(argument.getType()))
          continue;
        std::optional<Layout> incoming;
        for (Block *pred : block.getPredecessors()) {
          auto branch = dyn_cast<BranchOpInterface>(pred->getTerminator());
          if (!branch)
            continue;
          for (unsigned successor = 0;
               successor < pred->getTerminator()->getNumSuccessors();
               ++successor) {
            if (pred->getTerminator()->getSuccessor(successor) != &block)
              continue;
            Value forwarded =
                branch.getSuccessorOperands(successor)[argument.getArgNumber()];
            Layout next = forwarded ? valueLayout(forwarded, layouts)
                                    : *unknown(argument.getType());
            incoming = incoming ? join(*incoming, next) : next;
          }
        }
        if (incoming)
          changed |= update(argument, *incoming, layouts);
      }
    }
    func.walk(
        [&](Operation *op) { changed |= transfer(op, layouts, returns); });
    if (!changed)
      break;
  }
  return layouts;
}

static Signature resultSignature(func::FuncOp func, const LayoutMap &layouts) {
  Signature results(func.getNumResults());
  func.walk([&](func::ReturnOp ret) {
    for (unsigned i = 0; i < ret.getNumOperands(); ++i) {
      if (!isa<RankedTensorType>(ret.getOperand(i).getType()))
        continue;
      Layout next = valueLayout(ret.getOperand(i), layouts);
      results[i] = results[i] ? join(*results[i], next) : next;
    }
  });
  return results;
}

static Signature callSignature(func::CallOp call, const LayoutMap &layouts) {
  Signature result;
  for (Value operand : call.getOperands())
    result.push_back(isa<RankedTensorType>(operand.getType())
                         ? std::optional<Layout>(valueLayout(operand, layouts))
                         : std::nullopt);
  return result;
}

static Signature joinSignatures(const Signature &a, const Signature &b) {
  Signature result = a;
  for (unsigned i = 0; i < a.size(); ++i)
    if (a[i] && b[i])
      result[i] = join(*a[i], *b[i]);
  return result;
}

static bool losesInvariant(const Signature &before, const Signature &merged,
                           bool enabled) {
  if (!enabled)
    return false;
  for (auto [current, next] : llvm::zip(before, merged)) {
    if (!current || !next)
      continue;
    if (current->offset == 0 && next->offset == dyn)
      return true;
    for (auto [oldStride, newStride] :
         llvm::zip(current->strides, next->strides))
      if (oldStride != dyn && newStride == dyn)
        return true;
  }
  return false;
}

static Attribute toMemRefLayoutAttr(MLIRContext *context,
                                    RankedTensorType tensorType,
                                    const StridedLayoutSpec &spec) {
  // A dynamic outer stride represented by '?' does not establish contiguity.
  // An affine identity is legal only with provenance or a fully static proof.
  auto canonical = identity(tensorType);
  bool staticRowMajor = tensorType.hasStaticShape() && spec.offset == 0 &&
                        spec.strides == canonical->strides;
  if (spec.isIdentity || staticRowMajor)
    return AffineMapAttr::get(
        AffineMap::getMultiDimIdentityMap(tensorType.getRank(), context));
  return StridedLayoutAttr::get(context, spec.offset, spec.strides);
}

static void stamp(func::FuncOp func, const Signature &signature,
                  LayoutInferenceStats &stats) {
  if (func.isExternal())
    return;
  for (auto [index, layout] : llvm::enumerate(signature)) {
    Type inputType = func.getFunctionType().getInput(index);
    if (!layout || !isa<RankedTensorType>(inputType) ||
        func.getArgAttr(index, kBiShengIRBufferLayoutAttrName) ||
        func.getArgAttr(
            index,
            mlir::bufferization::BufferizationDialect::kBufferLayoutAttrName))
      continue;
    Attribute attr = toMemRefLayoutAttr(
        func.getContext(), cast<RankedTensorType>(inputType), *layout);
    func.setArgAttr(index, kBiShengIRBufferLayoutAttrName, attr);
    unsigned constants = layout->offset != dyn;
    for (int64_t stride : layout->strides)
      constants += stride != dyn;
    if (constants == 1 + layout->strides.size())
      ++stats.argsInferredStatic;
    else if (constants)
      ++stats.argsInferredPartialDynamic;
    else
      ++stats.argsInferredFullyDynamic;
  }
}

struct Site {
  func::CallOp call;
  Signature signature;
};
struct Cluster {
  Signature signature;
  SmallVector<func::CallOp> calls;
};

} // namespace

LogicalResult
runInterproceduralLayoutInference(ModuleOp moduleOp,
                                  const LayoutInferenceOptions &opts,
                                  LayoutInferenceStats *stats) {
  LayoutInferenceStats localStats;
  SmallVector<func::FuncOp> functions;
  for (func::FuncOp func : moduleOp.getOps<func::FuncOp>())
    functions.push_back(func);

  DenseMap<Operation *, unsigned> indegree;
  for (func::FuncOp func : functions)
    indegree[func.getOperation()] = 0;
  for (func::FuncOp func : functions)
    func.walk([&](func::CallOp call) {
      if (auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              call, call.getCalleeAttr()))
        if (indegree.count(callee.getOperation()))
          ++indegree[callee.getOperation()];
    });
  SmallVector<func::FuncOp> queue;
  for (func::FuncOp func : functions)
    if (indegree[func.getOperation()] == 0)
      queue.push_back(func);
  SmallVector<func::FuncOp> order;
  for (unsigned head = 0; head < queue.size(); ++head) {
    func::FuncOp func = queue[head];
    order.push_back(func);
    func.walk([&](func::CallOp call) {
      if (auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              call, call.getCalleeAttr()))
        if (auto it = indegree.find(callee.getOperation());
            it != indegree.end())
          if (--it->second == 0)
            queue.push_back(callee);
    });
  }
  if (order.size() != functions.size())
    return moduleOp.emitError(
        "layout inference requires an acyclic call graph");

  DenseMap<Operation *, SmallVector<Site>> sites;
  DenseMap<Operation *, Signature> returnLayouts;
  auto analyzeAndRecord = [&](func::FuncOp func) {
    if (func.isExternal())
      return;
    ++localStats.funcsAnalyzed;
    LayoutMap layouts = analyze(func, returnLayouts);
    returnLayouts[func.getOperation()] = resultSignature(func, layouts);
    func.walk([&](func::CallOp call) {
      if (auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              call, call.getCalleeAttr()))
        if (indegree.count(callee.getOperation()))
          sites[callee.getOperation()].push_back(
              {call, callSignature(call, layouts)});
    });
  };

  for (func::FuncOp func : order) {
    // Declarations have a fixed ABI, including an unstamped default layout.
    if (func.isExternal())
      continue;
    auto it = sites.find(func.getOperation());
    if (it == sites.end() || it->second.empty()) {
      // A root function has no inferred caller contract. Its static identity
      // argument layout is the natural default for a tensor entry boundary.
      Signature root;
      for (unsigned i = 0; i < func.getNumArguments(); ++i) {
        Type type = func.getFunctionType().getInput(i);
        Attribute existing = func.getArgAttr(i, kBiShengIRBufferLayoutAttrName);
        if (!existing)
          existing = func.getArgAttr(
              i,
              mlir::bufferization::BufferizationDialect::kBufferLayoutAttrName);
        auto previous = attributeLayout(existing, type);
        root.push_back(previous ? previous : identity(type));
      }
      stamp(func, root, localStats);
      analyzeAndRecord(func);
      continue;
    }

    SmallVector<Cluster> clusters;
    for (const Site &site : it->second) {
      bool merged = false;
      for (Cluster &cluster : clusters) {
        Signature combined = joinSignatures(cluster.signature, site.signature);
        if (losesInvariant(cluster.signature, combined,
                           opts.cloneOnStrideDegradation) ||
            losesInvariant(site.signature, combined,
                           opts.cloneOnStrideDegradation))
          continue;
        cluster.signature = std::move(combined);
        cluster.calls.push_back(site.call);
        ++localStats.callSitesMerged;
        merged = true;
        break;
      }
      if (merged)
        continue;
      if (opts.enableSelectiveCloning && !func.isExternal() &&
          clusters.size() < static_cast<size_t>(opts.maxClonesPerFunc) + 1) {
        clusters.push_back({site.signature, {site.call}});
        continue;
      }
      if (clusters.empty()) {
        clusters.push_back({site.signature, {site.call}});
      } else {
        // A bounded budget may require a loss of precision. Prefer the first
        // cluster, keeping the original symbol and its call sites consistent.
        clusters.front().signature =
            joinSignatures(clusters.front().signature, site.signature);
        clusters.front().calls.push_back(site.call);
        ++localStats.callSitesMerged;
      }
    }
    // Clone the original body before stamping the first specialization.
    SmallVector<func::FuncOp> specialized{func};
    for (unsigned i = 1; i < clusters.size(); ++i) {
      auto clone = cast<func::FuncOp>(func->clone());
      std::string name;
      unsigned suffix = i;
      do {
        name = (func.getSymName() + "_layout_" + Twine(suffix++)).str();
      } while (SymbolTable::lookupSymbolIn(moduleOp, name));
      clone.setSymName(name);
      moduleOp.getBody()->push_back(clone.getOperation());
      specialized.push_back(clone);
      ++localStats.funcsCloned;
    }
    for (auto [index, cluster] : llvm::enumerate(clusters)) {
      func::FuncOp target = specialized[index];
      stamp(target, cluster.signature, localStats);
      for (func::CallOp call : cluster.calls)
        if (index != 0)
          call.setCallee(target.getSymName());
      analyzeAndRecord(target);
    }
  }
  if (stats)
    *stats = localStats;
  return success();
}

} // namespace bishengir::bufferization
