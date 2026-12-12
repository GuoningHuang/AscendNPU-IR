//===- CEGARBufferizeSolver.cpp - Monotone copy constraint solver -===//
#include "bishengir/Dialect/Bufferization/Transforms/CEGARBufferizeSolver.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMTraits.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/CopyOpInterface.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

using namespace mlir;
namespace bishengir::bufferization {
namespace {
struct Edge {
  Value from, to;
  OpOperand *operand = nullptr;
  tensor::EmptyOp empty;
  tensor::InsertSliceOp insert;
  int64_t weight = 1;
  bool active = true;
  bool shortCircuit = false;
  bool guardedForward = false;
};
using Cut = SmallVector<unsigned>;
struct CalleeSummary {
  SmallVector<bool> read, written;
  SmallVector<SmallVector<unsigned>> resultAliasArgs;
};
using Summaries = DenseMap<Operation *, CalleeSummary>;
using CopyFreeCallees = DenseMap<Operation *, bool>;

static bool derivedFrom(Value value, Value arg, const Summaries &summaries,
                        unsigned depth = 0) {
  if (value == arg)
    return true;
  if (depth > 16)
    return false;
  if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    if (auto forOp = dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp())) {
      unsigned n = blockArg.getArgNumber();
      return n > 0 && n - 1 < forOp.getInitArgs().size() &&
             derivedFrom(forOp.getInitArgs()[n - 1], arg, summaries, depth + 1);
    }
  }
  if (auto select = value.getDefiningOp<arith::SelectOp>())
    return derivedFrom(select.getTrueValue(), arg, summaries, depth + 1) ||
           derivedFrom(select.getFalseValue(), arg, summaries, depth + 1);
  if (auto slice = value.getDefiningOp<tensor::ExtractSliceOp>())
    return derivedFrom(slice.getSource(), arg, summaries, depth + 1);
  if (auto expand = value.getDefiningOp<tensor::ExpandShapeOp>())
    return derivedFrom(expand.getSrc(), arg, summaries, depth + 1);
  if (auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>())
    return derivedFrom(collapse.getSrc(), arg, summaries, depth + 1);
  if (auto forOp = value.getDefiningOp<scf::ForOp>()) {
    auto result = cast<OpResult>(value);
    return derivedFrom(forOp.getInitArgs()[result.getResultNumber()], arg,
                       summaries, depth + 1);
  }
  if (auto ifOp = value.getDefiningOp<scf::IfOp>()) {
    unsigned n = cast<OpResult>(value).getResultNumber();
    for (Region &region : ifOp->getRegions())
      if (!region.empty() &&
          derivedFrom(region.front().getTerminator()->getOperand(n), arg,
                      summaries, depth + 1))
        return true;
  }
  if (auto call = value.getDefiningOp<func::CallOp>()) {
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        call, call.getCalleeAttr());
    auto found = summaries.find(callee);
    unsigned n = cast<OpResult>(value).getResultNumber();
    if (found != summaries.end() && n < found->second.resultAliasArgs.size())
      for (unsigned a : found->second.resultAliasArgs[n])
        if (derivedFrom(call.getOperand(a), arg, summaries, depth + 1))
          return true;
  }
  if (auto dps = dyn_cast_or_null<DestinationStyleOpInterface>(
          value.getDefiningOp())) {
    auto result = dyn_cast<OpResult>(value);
    if (result &&
        result.getResultNumber() < static_cast<unsigned>(dps.getNumDpsInits()))
      return derivedFrom(dps.getDpsInitOperand(result.getResultNumber())->get(),
                         arg, summaries, depth + 1);
  }
  return false;
}

static CalleeSummary summarize(func::FuncOp func, const Summaries &summaries) {
  CalleeSummary summary;
  summary.read.resize(func.getNumArguments());
  summary.written.resize(func.getNumArguments());
  summary.resultAliasArgs.resize(func.getFunctionType().getNumResults());
  if (func.isExternal()) {
    std::fill(summary.read.begin(), summary.read.end(), true);
    std::fill(summary.written.begin(), summary.written.end(), true);
    return summary;
  }
  func.walk([&](Operation *op) {
    for (OpOperand &use : op->getOpOperands()) {
      if (!isa<RankedTensorType>(use.get().getType()))
        continue;
      for (unsigned i = 0; i < func.getNumArguments(); ++i) {
        if (!derivedFrom(use.get(), func.getArgument(i), summaries))
          continue;
        if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
          if (dps.isDpsInit(&use))
            summary.written[i] = true;
          else
            summary.read[i] = true;
        } else if (auto call = dyn_cast<func::CallOp>(op)) {
          auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              call, call.getCalleeAttr());
          auto found = summaries.find(callee);
          if (found != summaries.end() &&
              use.getOperandNumber() < found->second.read.size()) {
            summary.read[i] |= found->second.read[use.getOperandNumber()];
            summary.written[i] |= found->second.written[use.getOperandNumber()];
          } else {
            summary.read[i] = true;
            summary.written[i] = true;
          }
        } else if (!isa<func::ReturnOp, scf::YieldOp, scf::ForOp, scf::IfOp,
                        arith::SelectOp>(op)) {
          summary.read[i] = true;
        }
      }
    }
    if (auto ret = dyn_cast<func::ReturnOp>(op))
      for (unsigned r = 0; r < ret.getNumOperands(); ++r)
        for (unsigned a = 0; a < func.getNumArguments(); ++a)
          if (derivedFrom(ret.getOperand(r), func.getArgument(a), summaries) &&
              !llvm::is_contained(summary.resultAliasArgs[r], a))
            summary.resultAliasArgs[r].push_back(a);
  });
  return summary;
}

static int64_t bytes(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !type.hasStaticShape())
    return 1 << 20;
  int64_t count = type.getNumElements();
  unsigned bits = type.getElementType().getIntOrFloatBitWidth();
  if (bits == 0 || count > std::numeric_limits<int64_t>::max() / bits)
    return 1 << 20;
  return std::max<int64_t>(1, (count * bits + 7) / 8);
}

static int64_t weight(Value value, Operation *owner) {
  int64_t cost = bytes(value);
  for (Operation *p = owner->getParentOp(); p; p = p->getParentOp()) {
    if (isa<scf::ForOp, scf::WhileOp>(p))
      cost = cost > std::numeric_limits<int64_t>::max() / 10
                 ? std::numeric_limits<int64_t>::max() / 10
                 : cost * 10;
  }
  return cost;
}

static bool tensorValue(Value v) { return isa<RankedTensorType>(v.getType()); }

static void addEdge(SmallVectorImpl<Edge> &edges, Value from, Value to,
                    OpOperand *operand, Operation *owner) {
  if (tensorValue(from) && tensorValue(to))
    edges.push_back(
        {from, to, operand, {}, {}, weight(from, owner), true, false});
}

static bool tracesMemrefWrite(mlir::bufferization::ToTensorOp toTensor) {
  SmallVector<Value> worklist{toTensor.getMemref()};
  DenseSet<Value> seen;
  bool written = false;
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (!seen.insert(current).second)
      continue;
    if (auto view =
            dyn_cast_or_null<ViewLikeOpInterface>(current.getDefiningOp()))
      worklist.push_back(view.getViewSource());
    if (auto select = current.getDefiningOp<arith::SelectOp>()) {
      worklist.push_back(select.getTrueValue());
      worklist.push_back(select.getFalseValue());
    }
    if (auto forOp = current.getDefiningOp<scf::ForOp>()) {
      unsigned i = cast<OpResult>(current).getResultNumber();
      worklist.push_back(forOp.getInitArgs()[i]);
      worklist.push_back(forOp.getRegionIterArgs()[i]);
      worklist.push_back(forOp.getBody()->getTerminator()->getOperand(i));
    }
    if (auto ifOp = current.getDefiningOp<scf::IfOp>()) {
      unsigned i = cast<OpResult>(current).getResultNumber();
      for (Region &region : ifOp->getRegions())
        if (!region.empty())
          worklist.push_back(region.front().getTerminator()->getOperand(i));
    }
    if (auto arg = dyn_cast<BlockArgument>(current)) {
      Operation *parent = arg.getOwner()->getParentOp();
      if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
        if (arg.getArgNumber() > 0 &&
            arg.getArgNumber() - 1 < forOp.getInitArgs().size())
          worklist.push_back(forOp.getInitArgs()[arg.getArgNumber() - 1]);
      }
    }
    for (OpOperand &use : current.getUses()) {
      Operation *op = use.getOwner();
      if (op == toTensor)
        continue;
      if (isa<mlir::bufferization::ToTensorOp>(op))
        return true;
      if (auto view = dyn_cast<ViewLikeOpInterface>(op)) {
        if (view.getViewSource() == current)
          for (Value result : op->getResults())
            if (isa<BaseMemRefType>(result.getType()))
              worklist.push_back(result);
      } else if (isa<arith::SelectOp>(op)) {
        if (isa<BaseMemRefType>(op->getResult(0).getType()))
          worklist.push_back(op->getResult(0));
      } else if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        unsigned n = use.getOperandNumber();
        if (n >= 3 && n - 3 < forOp.getRegionIterArgs().size()) {
          worklist.push_back(forOp.getRegionIterArgs()[n - 3]);
          worklist.push_back(forOp.getResult(n - 3));
        }
      } else if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        for (Value result : ifOp->getResults())
          if (isa<BaseMemRefType>(result.getType()))
            worklist.push_back(result);
      } else if (auto yield = dyn_cast<scf::YieldOp>(op)) {
        Operation *parent = yield->getParentOp();
        unsigned index = use.getOperandNumber();
        if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
          if (index < forOp.getNumResults())
            worklist.push_back(forOp.getResult(index));
        } else if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
          if (index < ifOp.getNumResults())
            worklist.push_back(ifOp.getResult(index));
        }
      }
      bool isWrite = false;
      if (auto dps = dyn_cast<DestinationStyleOpInterface>(op))
        isWrite = dps.isDpsInit(&use);
      if (auto copy = dyn_cast<CopyOpInterface>(op))
        isWrite |= copy.getTarget() == current;
      if (auto store = dyn_cast<memref::StoreOp>(op))
        isWrite |= store.getMemRef() == current;
      if (isWrite && utils::isBeforeInMemoryView(op, toTensor))
        written = true;
    }
  }
  return written;
}

static LogicalResult bridgeToTensor(ModuleOp module, CEGARSolverStats &stats) {
  IRRewriter rewriter(module.getContext());
  SmallVector<mlir::bufferization::ToTensorOp> toTensors;
  module.walk(
      [&](mlir::bufferization::ToTensorOp op) { toTensors.push_back(op); });
  for (auto op : toTensors) {
    Value ref = op.getMemref();
    if (auto type = dyn_cast<MemRefType>(ref.getType())) {
      if (type.getMemorySpace()) {
        rewriter.setInsertionPoint(op);
        auto plain = MemRefType::get(type.getShape(), type.getElementType(),
                                     type.getLayout());
        Value cast =
            rewriter.create<memref::MemorySpaceCastOp>(op.getLoc(), plain, ref);
        op.getMemrefMutable().assign(cast);
      }
    }
    if (!op.getWritable() || !tracesMemrefWrite(op))
      continue;
    ++stats.toTensorWritesExposed;
    op->setAttr("cegar.written_tensor_definition", rewriter.getUnitAttr());
    bool writableConsumer = false;
    for (OpOperand &use : op.getResult().getUses()) {
      if (auto dps = dyn_cast<DestinationStyleOpInterface>(use.getOwner()))
        writableConsumer |= dps.isDpsInit(&use);
      if (isa<func::CallOp>(use.getOwner()))
        writableConsumer = true;
    }
    if (writableConsumer) {
      rewriter.setInsertionPointAfter(op);
      auto copy = utils::createAllocTensorOp(rewriter, op.getLoc(),
                                             op.getResult(), /*copy=*/true);
      copy->setAttr("to_be_replaced", rewriter.getUnitAttr());
      rewriter.replaceAllUsesExcept(op.getResult(), copy.getResult(), copy);
      ++stats.copiesInserted;
    }
  }
  return success();
}

static bool isInCFGCycle(Block *block) {
  if (block->getParent()->hasOneBlock())
    return false;
  SmallVector<Block *> queue(block->getSuccessors());
  DenseSet<Block *> seen;
  for (size_t i = 0; i < queue.size(); ++i) {
    Block *next = queue[i];
    if (next == block)
      return true;
    if (seen.insert(next).second)
      for (Block *successor : next->getSuccessors())
        queue.push_back(successor);
  }
  return false;
}

static bool localDestination(Value value) {
  if (value.getDefiningOp<tensor::EmptyOp>() ||
      value.getDefiningOp<mlir::bufferization::AllocTensorOp>())
    return true;
  if (auto slice = value.getDefiningOp<tensor::ExtractSliceOp>())
    return localDestination(slice.getSource());
  return false;
}

static Value uniqueInPlaceCallInput(Value result, const Summaries &summaries,
                                    const CopyFreeCallees &copyFree) {
  auto call = result.getDefiningOp<func::CallOp>();
  if (!call)
    return {};
  auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      call, call.getCalleeAttr());
  auto found = summaries.find(callee);
  auto isCopyFree = copyFree.find(callee);
  unsigned resultIndex = cast<OpResult>(result).getResultNumber();
  if (found == summaries.end() || isCopyFree == copyFree.end() ||
      !isCopyFree->second ||
      resultIndex >= found->second.resultAliasArgs.size())
    return {};
  ArrayRef<unsigned> aliases = found->second.resultAliasArgs[resultIndex];
  if (aliases.size() != 1 || aliases.front() >= call.getNumOperands() ||
      call.getOperand(aliases.front()).getType() != result.getType())
    return {};
  // Every exit must return the same argument. A union of return aliases from
  // different exits is insufficient evidence of equivalent buffers.
  bool allReturnsAlias = true;
  callee.walk([&](func::ReturnOp ret) {
    if (resultIndex >= ret.getNumOperands() ||
        !derivedFrom(ret.getOperand(resultIndex),
                     callee.getArgument(aliases.front()), summaries))
      allReturnsAlias = false;
  });
  return allReturnsAlias ? call.getOperand(aliases.front()) : Value();
}

static bool isNoOpInsertSlice(tensor::InsertSliceOp insert,
                              const Summaries &summaries,
                              const CopyFreeCallees &copyFree) {
  Value source = insert.getSource();
  for (unsigned depth = 0; depth < 16; ++depth) {
    if (auto loop = source.getDefiningOp<scf::ForOp>()) {
      unsigned i = cast<OpResult>(source).getResultNumber();
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      if (yield.getOperand(i) != loop.getRegionIterArgs()[i])
        return false;
      source = loop.getInitArgs()[i];
      continue;
    }
    if (auto castOp = source.getDefiningOp<tensor::CastOp>()) {
      source = castOp.getSource();
      continue;
    }
    if (auto transfer = source.getDefiningOp<vector::TransferWriteOp>()) {
      if (transfer.getSource().getType() != insert.getSource().getType() ||
          transfer.getResult().getType() != source.getType())
        return false;
      source = transfer.getSource();
      continue;
    }
    if (auto result = dyn_cast<OpResult>(source)) {
      if (auto dps = dyn_cast<DestinationStyleOpInterface>(result.getOwner());
          dps && !isa<tensor::InsertSliceOp>(result.getOwner()) &&
          result.getResultNumber() <
              static_cast<unsigned>(dps.getNumDpsInits())) {
        Value init = dps.getDpsInitOperand(result.getResultNumber())->get();
        if (init.getType() == source.getType()) {
          source = init;
          continue;
        }
      }
    }
    if (Value input = uniqueInPlaceCallInput(source, summaries, copyFree)) {
      source = input;
      continue;
    }
    if (auto collapse = source.getDefiningOp<tensor::CollapseShapeOp>()) {
      // Only an inverse expand/collapse around an equivalent call preserves
      // the original subview's coordinates and reassociation.
      Value expanded =
          uniqueInPlaceCallInput(collapse.getSrc(), summaries, copyFree);
      auto expand = expanded ? expanded.getDefiningOp<tensor::ExpandShapeOp>()
                             : tensor::ExpandShapeOp();
      if (!expand || collapse.getReassociation() != expand.getReassociation() ||
          collapse.getResult().getType() != expand.getSrc().getType())
        return false;
      source = expand.getSrc();
      continue;
    }
    auto slice = source.getDefiningOp<tensor::ExtractSliceOp>();
    return slice && slice.getSource() == insert.getDest() &&
           llvm::equal(slice.getMixedOffsets(), insert.getMixedOffsets()) &&
           llvm::equal(slice.getMixedSizes(), insert.getMixedSizes()) &&
           llvm::equal(slice.getMixedStrides(), insert.getMixedStrides());
  }
  return false;
}

static bool canShortCircuitAt(tensor::EmptyOp empty,
                              tensor::InsertSliceOp insert,
                              DominanceInfo &dominance) {
  if (empty->getParentRegion() != insert->getParentRegion() ||
      !dominance.dominates(insert.getDest(), empty))
    return false;
  auto available = [&](ArrayRef<OpFoldResult> indices) {
    return llvm::all_of(indices, [&](OpFoldResult index) {
      auto value = dyn_cast<Value>(index);
      return !value || dominance.dominates(value, empty);
    });
  };
  return available(insert.getMixedOffsets()) &&
         available(insert.getMixedSizes()) &&
         available(insert.getMixedStrides());
}

static bool isDeclaredInPlaceCustomOutput(Operation *op,
                                          DestinationStyleOpInterface dps,
                                          unsigned outputIndex, Value init) {
  std::optional<int32_t> inputIndex;
  if (auto custom = dyn_cast<hivm::CustomOp>(op))
    inputIndex = custom.getInplaceInputIndexForOutput(outputIndex);
  else if (auto macro = dyn_cast<hivm::CustomMacroOp>(op))
    inputIndex = macro.getInplaceInputIndexForOutput(outputIndex);
  if (!inputIndex || *inputIndex < 0)
    return false;
  auto inputs = dps.getDpsInputOperands();
  return static_cast<unsigned>(*inputIndex) < inputs.size() &&
         inputs[*inputIndex]->get() == init;
}

static void gatherEdges(func::FuncOp func, SmallVectorImpl<Edge> &edges,
                        const CEGARSolverOptions &options,
                        const Summaries &summaries,
                        const CopyFreeCallees &copyFree) {
  DominanceInfo dominance(func);
  func.walk([&](Operation *op) {
    if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
      for (int64_t i = 0; i < dps.getNumDpsInits(); ++i) {
        OpOperand *init = dps.getDpsInitOperand(i);
        // Memref DPS ops (e.g. hivm.hir.store) have outs but no tensor
        // results. Their init number is not a valid tied result number.
        if (!tensorValue(init->get()) ||
            i >= static_cast<int64_t>(op->getNumResults()))
          continue;
        if (auto result = dps.getTiedOpResult(init)) {
          if (auto insert = dyn_cast<tensor::InsertSliceOp>(op);
              insert && isNoOpInsertSlice(insert, summaries, copyFree))
            addEdge(edges, init->get(), result, nullptr, op);
          else if (isDeclaredInPlaceCustomOutput(op, dps, i, init->get()))
            addEdge(edges, init->get(), result, nullptr, op);
          else
            addEdge(edges, init->get(), result, init, op);
        }
      }
    }
    if (auto branch = dyn_cast<BranchOpInterface>(op)) {
      for (unsigned s = 0; s < op->getNumSuccessors(); ++s) {
        Block *successor = op->getSuccessor(s);
        auto forwarded = branch.getSuccessorOperands(s);
        for (unsigned a = forwarded.getProducedOperandCount();
             a < forwarded.size() && a < successor->getNumArguments(); ++a) {
          Value value = forwarded[a];
          if (value)
            addEdge(edges, value, successor->getArgument(a),
                    &op->getOpOperand(forwarded.getOperandIndex(a)), op);
        }
      }
    }
    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op))
      addEdge(edges, slice.getSource(), slice.getResult(), nullptr, op);
    if (auto expand = dyn_cast<tensor::ExpandShapeOp>(op))
      addEdge(edges, expand.getSrc(), expand.getResult(), nullptr, op);
    if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(op))
      addEdge(edges, collapse.getSrc(), collapse.getResult(), nullptr, op);
    if (auto call = dyn_cast<func::CallOp>(op)) {
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      auto found = summaries.find(callee);
      if (found != summaries.end()) {
        const CalleeSummary &summary = found->second;
        for (unsigned a = 0;
             a < call.getNumOperands() && a < summary.written.size(); ++a) {
          if (!summary.written[a] || !tensorValue(call.getOperand(a)))
            continue;
          bool hasAliasResult = false;
          for (unsigned r = 0;
               r < call.getNumResults() && r < summary.resultAliasArgs.size();
               ++r) {
            if (llvm::is_contained(summary.resultAliasArgs[r], a)) {
              addEdge(edges, call.getOperand(a), call.getResult(r),
                      &call->getOpOperand(a), call);
              hasAliasResult = true;
            }
          }
          if (!hasAliasResult)
            addEdge(edges, call.getOperand(a), call.getOperand(a),
                    &call->getOpOperand(a), call);
        }
      }
    }
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
      for (unsigned i = 0; i < forOp.getInitArgs().size(); ++i) {
        addEdge(edges, forOp.getInitArgs()[i], forOp.getRegionIterArgs()[i],
                &forOp.getInitArgsMutable()[i], op);
        addEdge(edges, yield.getOperand(i), forOp.getRegionIterArgs()[i],
                &yield->getOpOperand(i), yield);
        addEdge(edges, forOp.getRegionIterArgs()[i], forOp.getResult(i),
                nullptr, op);
      }
    }
    if (auto scopeOp = dyn_cast<scope::ScopeOp>(op)) {
      auto ret = dyn_cast<scope::ReturnOp>(scopeOp.getBody()->getTerminator());
      if (ret)
        for (unsigned i = 0;
             i < scopeOp.getNumResults() && i < ret.getNumOperands(); ++i)
          addEdge(edges, ret.getOperand(i), scopeOp.getResult(i), nullptr, op);
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      for (Region &region : ifOp->getRegions()) {
        if (region.empty())
          continue;
        auto yield = dyn_cast<scf::YieldOp>(region.front().getTerminator());
        if (!yield)
          continue;
        for (unsigned i = 0; i < ifOp.getNumResults(); ++i)
          addEdge(edges, yield.getOperand(i), ifOp.getResult(i),
                  &yield->getOpOperand(i), yield);
      }
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
      for (unsigned i = 0; i < whileOp.getInits().size(); ++i)
        addEdge(edges, whileOp.getInits()[i], whileOp.getBeforeArguments()[i],
                &whileOp.getInitsMutable()[i], op);
      auto condition = whileOp.getConditionOp();
      for (unsigned i = 0; i < condition.getArgs().size(); ++i)
        addEdge(edges, condition.getArgs()[i], whileOp.getAfterArguments()[i],
                &condition->getOpOperand(i + 1), condition);
      for (unsigned i = 0;
           i < condition.getArgs().size() && i < whileOp.getNumResults(); ++i)
        addEdge(edges, condition.getArgs()[i], whileOp.getResult(i), nullptr,
                op);
      auto yield = whileOp.getYieldOp();
      for (unsigned i = 0; i < yield.getNumOperands(); ++i)
        addEdge(edges, yield.getOperand(i), whileOp.getBeforeArguments()[i],
                &yield->getOpOperand(i), yield);
    }
    if (auto select = dyn_cast<arith::SelectOp>(op)) {
      // Forward an arm only toward a writable result. Reverse traversal
      // would incorrectly alias the two mutually exclusive arms.
      if (tensorValue(select.getResult())) {
        for (Value arm : {select.getTrueValue(), select.getFalseValue()})
          edges.push_back({arm,
                           select.getResult(),
                           nullptr,
                           {},
                           {},
                           weight(arm, op),
                           true,
                           false,
                           true});
      }
    }
    if (!options.enableShortCircuiting)
      return;
    auto insert = dyn_cast<tensor::InsertSliceOp>(op);
    if (!insert || !tensorValue(insert.getDest()) ||
        !localDestination(insert.getDest()))
      return;
    Value source = insert.getSource();
    DenseSet<Value> seen;
    while (seen.insert(source).second) {
      if (auto empty = source.getDefiningOp<tensor::EmptyOp>()) {
        auto sliceType = dyn_cast<RankedTensorType>(source.getType());
        auto destType = dyn_cast<RankedTensorType>(insert.getDest().getType());
        if (sliceType && destType &&
            sliceType.getElementType() == destType.getElementType() &&
            sliceType == insert.getSource().getType() && empty->hasOneUse() &&
            sliceType.hasStaticShape() &&
            canShortCircuitAt(empty, insert, dominance))
          edges.push_back({source, insert.getDest(), nullptr, empty, insert,
                           weight(insert.getDest(), op), true, true});
        break;
      }
      auto *producer = source.getDefiningOp();
      auto dps = dyn_cast_or_null<DestinationStyleOpInterface>(producer);
      if (!dps || !source.hasOneUse())
        break;
      auto result = dyn_cast<OpResult>(source);
      if (!result)
        break;
      OpOperand *init = dps.getTiedOpOperand(result);
      if (!init || !tensorValue(init->get()))
        break;
      source = init->get();
    }
  });
}

static bool identicalView(Value lhs, Value rhs) {
  if (lhs == rhs)
    return true;
  auto a = lhs.getDefiningOp<tensor::ExtractSliceOp>();
  auto b = rhs.getDefiningOp<tensor::ExtractSliceOp>();
  if (!a && !b)
    return true; // The active alias path already proves a shared root.
  if (!a || !b || !llvm::equal(a.getMixedOffsets(), b.getMixedOffsets()) ||
      !llvm::equal(a.getMixedSizes(), b.getMixedSizes()) ||
      !llvm::equal(a.getMixedStrides(), b.getMixedStrides()))
    return false;
  return identicalView(a.getSource(), b.getSource());
}

static bool forwardSSAPath(Value from, Value to, ArrayRef<Edge> edges) {
  SmallVector<Value> worklist{from};
  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (value == to)
      return true;
    if (!seen.insert(value).second)
      continue;
    for (OpOperand &use : value.getUses()) {
      Operation *op = use.getOwner();
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        for (unsigned i = 0; i < loop.getInitArgs().size(); ++i)
          if (&use == &loop.getInitArgsMutable()[i]) {
            worklist.push_back(loop.getRegionIterArgs()[i]);
            if (i < loop.getNumResults())
              worklist.push_back(loop.getResult(i));
          }
      } else if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
        for (unsigned i = 0; i < whileOp.getInits().size(); ++i)
          if (&use == &whileOp.getInitsMutable()[i])
            worklist.push_back(whileOp.getBeforeArguments()[i]);
      } else if (auto cond = dyn_cast<scf::ConditionOp>(op)) {
        if (use.getOperandNumber() > 0) {
          unsigned i = use.getOperandNumber() - 1;
          if (auto whileOp = dyn_cast<scf::WhileOp>(cond->getParentOp())) {
            if (i < whileOp.getAfterArguments().size())
              worklist.push_back(whileOp.getAfterArguments()[i]);
            if (i < whileOp.getNumResults())
              worklist.push_back(whileOp.getResult(i));
          }
        }
      } else if (auto yield = dyn_cast<scf::YieldOp>(op)) {
        unsigned i = use.getOperandNumber();
        if (auto loop = dyn_cast<scf::ForOp>(yield->getParentOp())) {
          if (i < loop.getNumResults())
            worklist.push_back(loop.getResult(i));
        } else if (auto ifOp = dyn_cast<scf::IfOp>(yield->getParentOp())) {
          if (i < ifOp.getNumResults())
            worklist.push_back(ifOp.getResult(i));
        } else if (auto whileOp =
                       dyn_cast<scf::WhileOp>(yield->getParentOp())) {
          // Forward only to the loop exit result, never back across the
          // while backedge into before/after block arguments.
          if (i < whileOp.getNumResults())
            worklist.push_back(whileOp.getResult(i));
        }
        // Never revisit a loop iter_arg through its yield: that crosses a
        // loop backedge and mistakes a future value for an earlier one.
      } else if (isa<scope::ReturnOp>(op)) {
        if (auto scopeOp = dyn_cast<scope::ScopeOp>(op->getParentOp()))
          if (use.getOperandNumber() < scopeOp.getNumResults())
            worklist.push_back(scopeOp.getResult(use.getOperandNumber()));
      } else if (auto branch = dyn_cast<BranchOpInterface>(op)) {
        for (unsigned s = 0; s < op->getNumSuccessors(); ++s) {
          Block *successor = op->getSuccessor(s);
          if (isInCFGCycle(successor))
            continue;
          auto forwarded = branch.getSuccessorOperands(s);
          for (unsigned a = forwarded.getProducedOperandCount();
               a < forwarded.size() && a < successor->getNumArguments(); ++a)
            if (&use == &op->getOpOperand(forwarded.getOperandIndex(a)))
              worklist.push_back(successor->getArgument(a));
        }
      } else if (auto insert = dyn_cast<tensor::InsertSliceOp>(op)) {
        if (&use == &insert.getSourceMutable() ||
            &use == &insert.getDestMutable())
          worklist.push_back(insert.getResult());
      } else if (auto select = dyn_cast<arith::SelectOp>(op)) {
        if (use.getOperandNumber() > 0)
          worklist.push_back(select.getResult());
      } else if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op)) {
        if (&use == &slice.getSourceMutable())
          worklist.push_back(slice.getResult());
      } else if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
                     tensor::CastOp, tensor::BitcastOp>(op)) {
        if (op->getNumResults() == 1)
          worklist.push_back(op->getResult(0));
      } else if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
        if (dps.isDpsInit(&use)) {
          for (unsigned i = 0;
               i < dps.getNumDpsInits() && i < op->getNumResults(); ++i)
            if (dps.getDpsInitOperand(i) == &use)
              worklist.push_back(op->getResult(i));
        }
      } else if (isa<func::CallOp>(op)) {
        for (const Edge &edge : edges)
          if (edge.operand == &use && edge.from == value && edge.to != value)
            worklist.push_back(edge.to);
      }
    }
  }
  return false;
}

static bool disjointOuterSliceIterations(Value readVal, OpOperand *read,
                                         Operation *writer) {
  auto insert = dyn_cast<tensor::InsertSliceOp>(read->getOwner());
  auto inner = readVal.getDefiningOp<scf::ForOp>();
  if (!insert || &insert.getSourceMutable() != read || !inner ||
      !inner->isAncestor(writer))
    return false;
  unsigned result = cast<OpResult>(readVal).getResultNumber();
  auto source =
      inner.getInitArgs()[result].getDefiningOp<tensor::ExtractSliceOp>();
  if (!source || source.getSource() != insert.getDest() ||
      !llvm::equal(source.getMixedOffsets(), insert.getMixedOffsets()) ||
      !llvm::equal(source.getMixedSizes(), insert.getMixedSizes()) ||
      !llvm::equal(source.getMixedStrides(), insert.getMixedStrides()))
    return false;
  auto outer = insert->getParentOfType<scf::ForOp>();
  auto step = outer ? outer.getStep().getDefiningOp<arith::ConstantIndexOp>()
                    : arith::ConstantIndexOp();
  if (!outer || !outer->isAncestor(inner) || !step || step.value() < 1)
    return false;
  for (unsigned d = 0; d < insert.getMixedOffsets().size(); ++d) {
    auto iv = dyn_cast<Value>(insert.getMixedOffsets()[d]);
    auto size = getConstantIntValue(insert.getMixedSizes()[d]);
    auto stride = getConstantIntValue(insert.getMixedStrides()[d]);
    if (iv == outer.getInductionVar() && size && *size == 1 && stride &&
        *stride == 1)
      return true;
  }
  return false;
}

static bool isInPlaceSafeElementwise(Operation *op, OpOperand *read,
                                     OpOperand *write) {
  if (!hivm::detail::isElemwiseNaryOpImpl(op) ||
      read->get().getType() != write->get().getType())
    return false;
  auto broadcast = op->getAttrOfType<DenseI64ArrayAttr>("broadcast");
  auto transpose = op->getAttrOfType<DenseI64ArrayAttr>("transpose");
  return (!broadcast || broadcast.empty()) && (!transpose || transpose.empty());
}

static bool isForwardSSAProducer(Value edgeTo, OpOperand *read,
                                 Operation *writer, DominanceInfo &dominance,
                                 ArrayRef<Edge> edges) {
  Value readVal = read->get();
  if (!forwardSSAPath(edgeTo, readVal, edges))
    return false;
  Operation *readOp = read->getOwner();
  // A CFG cycle may re-execute the writer before the same SSA read.
  if (isInCFGCycle(writer->getBlock()) || isInCFGCycle(readOp->getBlock()))
    return false;
  // forwardSSAPath never crosses any loop backedge. Therefore, if `writer`
  // (or an enclosing structured op of `writer` that does not enclose `readOp`)
  // dominates `readOp`, `writer` produces `edgeTo` strictly before `readOp`
  // consumes `readVal` on every dynamic iteration without re-executing in
  // between.
  Operation *anchor = writer;
  while (anchor && !dominance.dominates(anchor, readOp)) {
    Operation *parent = anchor->getParentOp();
    if (!parent ||
        !isa<scf::ForOp, scf::IfOp, scf::WhileOp, scope::ScopeOp>(parent) ||
        parent->isAncestor(readOp))
      break;
    anchor = parent;
  }
  if (anchor && dominance.dominates(anchor, readOp))
    return true;
  return disjointOuterSliceIterations(readVal, read, writer);
}

static Cut shortestPath(Value start, Value goal, ArrayRef<Edge> edges) {
  if (start == goal)
    return {};
  DenseMap<Value, std::pair<Value, unsigned>> predecessor;
  SmallVector<Value> queue{start};
  predecessor.try_emplace(start, Value(), 0);
  for (size_t head = 0; head < queue.size(); ++head) {
    Value value = queue[head];
    for (unsigned i = 0; i < edges.size(); ++i) {
      const Edge &edge = edges[i];
      if (!edge.active || edge.shortCircuit)
        continue;
      Value other;
      if (edge.from == value)
        other = edge.to;
      else if (edge.to == value && !edge.guardedForward)
        other = edge.from;
      if (!other || !predecessor.try_emplace(other, value, i).second)
        continue;
      if (other == goal) {
        Cut path;
        for (Value at = goal; at != start; at = predecessor[at].first)
          path.push_back(predecessor[at].second);
        return path;
      }
      queue.push_back(other);
    }
  }
  return {};
}

static bool addCut(SmallVectorImpl<Cut> &cuts, Cut cut) {
  llvm::sort(cut);
  cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
  if (cut.empty())
    return false;
  for (const Cut &existing : cuts)
    if (existing == cut)
      return false;
  cuts.push_back(std::move(cut));
  return true;
}

static bool cuttable(const Edge &edge) {
  if (!edge.operand && !edge.shortCircuit)
    return false;
  return edge.shortCircuit || !edge.from.getDefiningOp<tensor::EmptyOp>() ||
         !edge.from.hasOneUse();
}

static SmallVector<unsigned> solveCuts(ArrayRef<Edge> edges, ArrayRef<Cut> cuts,
                                       unsigned exactLimit) {
  SmallVector<unsigned> selected;
  if (cuts.empty())
    return selected;
  if (edges.size() > exactLimit) {
    SmallVector<bool> covered(cuts.size(), false);
    for (unsigned left = cuts.size(); left;) {
      unsigned best = edges.size();
      double score = -1;
      for (unsigned e = 0; e < edges.size(); ++e) {
        if (!cuttable(edges[e]))
          continue;
        unsigned count = 0;
        for (unsigned i = 0; i < cuts.size(); ++i)
          if (!covered[i] && llvm::is_contained(cuts[i], e))
            ++count;
        double value =
            static_cast<double>(count) /
            static_cast<double>(std::max<int64_t>(1, edges[e].weight));
        if (count && value > score) {
          score = value;
          best = e;
        }
      }
      if (best == edges.size())
        break;
      selected.push_back(best);
      for (unsigned i = 0; i < cuts.size(); ++i)
        if (!covered[i] && llvm::is_contained(cuts[i], best)) {
          covered[i] = true;
          --left;
        }
    }
    return selected;
  }
  SmallVector<bool> chosen(edges.size(), false), bestChosen;
  int64_t bestCost = std::numeric_limits<int64_t>::max();
  auto branch = [&](auto &&self, int64_t cost) -> void {
    if (cost >= bestCost)
      return;
    const Cut *next = nullptr;
    for (const Cut &cut : cuts) {
      if (llvm::any_of(cut, [&](unsigned e) { return chosen[e]; }))
        continue;
      if (!next || cut.size() < next->size())
        next = &cut;
    }
    if (!next) {
      bestCost = cost;
      bestChosen.assign(chosen.begin(), chosen.end());
      return;
    }
    SmallVector<unsigned> ordered(*next);
    llvm::sort(ordered, [&](unsigned a, unsigned b) {
      if (edges[a].weight != edges[b].weight)
        return edges[a].weight < edges[b].weight;
      auto inIf = [&](unsigned e) {
        return edges[e].operand &&
               isa<scf::IfOp>(edges[e].operand->getOwner()->getParentOp());
      };
      if (inIf(a) != inIf(b))
        return inIf(a);
      return a < b;
    });
    for (unsigned e : ordered) {
      if (!cuttable(edges[e]))
        continue;
      if (edges[e].weight >= bestCost - cost)
        continue;
      chosen[e] = true;
      self(self, cost + edges[e].weight);
      chosen[e] = false;
    }
  };
  branch(branch, 0);
  for (unsigned i = 0; i < bestChosen.size(); ++i)
    if (bestChosen[i])
      selected.push_back(i);
  return selected;
}

static SmallVector<unsigned>
solveComponents(ArrayRef<Edge> edges, ArrayRef<Cut> cuts, unsigned exactLimit,
                CEGARSolverStats &stats, bool countComponents) {
  SmallVector<unsigned> parent;
  for (unsigned i = 0; i < edges.size(); ++i)
    parent.push_back(i);
  auto root = [&](unsigned n) {
    while (parent[n] != n) {
      parent[n] = parent[parent[n]];
      n = parent[n];
    }
    return n;
  };
  DenseMap<Value, unsigned> first;
  for (unsigned i = 0; i < edges.size(); ++i)
    for (Value value : {edges[i].from, edges[i].to}) {
      auto inserted = first.try_emplace(value, i);
      if (!inserted.second)
        parent[root(i)] = root(inserted.first->second);
    }
  DenseMap<unsigned, SmallVector<unsigned>> groups;
  for (unsigned i = 0; i < edges.size(); ++i)
    groups[root(i)].push_back(i);
  if (countComponents)
    stats.componentsSolved += groups.size();
  SmallVector<unsigned> result;
  for (auto &group : groups) {
    SmallVector<Edge> localEdges;
    DenseMap<unsigned, unsigned> toLocal;
    for (unsigned e : group.second) {
      toLocal[e] = localEdges.size();
      localEdges.push_back(edges[e]);
    }
    SmallVector<Cut> localCuts;
    for (const Cut &cut : cuts) {
      if (!toLocal.count(cut.front()))
        continue;
      Cut local;
      for (unsigned e : cut)
        if (auto found = toLocal.find(e); found != toLocal.end())
          local.push_back(found->second);
      localCuts.push_back(std::move(local));
    }
    for (unsigned e : solveCuts(localEdges, localCuts, exactLimit))
      result.push_back(group.second[e]);
  }
  return result;
}

static void materializeCut(Edge &edge, IRRewriter &rewriter,
                           CEGARSolverStats &stats) {
  if (!edge.operand || !tensorValue(edge.operand->get()))
    return;
  OpOperand *operand = edge.operand;
  Value source = operand->get();
  if (auto scope = source.getDefiningOp<scope::ScopeOp>()) {
    if (isa<scf::YieldOp>(operand->getOwner()) &&
        scope->hasAttr(hivm::PreloadNumAttr::name)) {
      auto result = cast<OpResult>(source);
      Operation *term = scope.getBody()->getTerminator();
      Value inner = term->getOperand(result.getResultNumber());
      rewriter.setInsertionPoint(term);
      Value copy = utils::createAllocTensorOp(rewriter, term->getLoc(), inner,
                                              /*copy=*/true);
      term->setOperand(result.getResultNumber(), copy);
      ++stats.copiesInserted;
      return;
    }
  }
  bool needCopy = true;
  if (source.getDefiningOp<tensor::EmptyOp>()) {
    needCopy = false;
  } else if (auto alloc =
                 source.getDefiningOp<mlir::bufferization::AllocTensorOp>();
             alloc && !alloc.getCopy()) {
    needCopy = false;
  } else if (auto dps =
                 dyn_cast<DestinationStyleOpInterface>(operand->getOwner());
             dps && dps.isDpsInit(operand) &&
             !isa<tensor::InsertSliceOp, tensor::InsertOp,
                  vector::TransferWriteOp>(operand->getOwner())) {
    if (auto bufIface = dyn_cast<mlir::bufferization::BufferizableOpInterface>(
            operand->getOwner())) {
      mlir::bufferization::OneShotBufferizationOptions defaultOpts;
      mlir::bufferization::AnalysisState defaultState(defaultOpts);
      if (!bufIface.bufferizesToMemoryRead(*operand, defaultState))
        needCopy = false;
    }
  }
  rewriter.setInsertionPoint(operand->getOwner());
  Value copy = utils::createAllocTensorOp(
      rewriter, operand->getOwner()->getLoc(), source, /*copy=*/needCopy);
  operand->set(copy);
  stats.copiesInserted += needCopy;
}

// Only one acyclic block gives an unambiguous order for a moved write.
static bool isDeclaredInPlaceCustomRead(Operation *writer, OpOperand *read,
                                        OpOperand *write) {
  auto dps = dyn_cast<DestinationStyleOpInterface>(writer);
  if (!dps || read->get() != write->get())
    return false;
  for (unsigned i = 0; i < static_cast<unsigned>(dps.getNumDpsInits()); ++i)
    if (dps.getDpsInitOperand(i) == write &&
        isDeclaredInPlaceCustomOutput(writer, dps, i, write->get()))
      return true;
  return false;
}

static bool strictlyBeforeInAcyclicBlock(Operation *first, Operation *second) {
  if (first->getBlock() != second->getBlock() ||
      isInCFGCycle(first->getBlock()))
    return false;
  for (Operation *parent = first->getParentOp(); parent;
       parent = parent->getParentOp())
    if (isa<scf::ForOp, scf::WhileOp, scf::ParallelOp>(parent))
      return false;
  return first->isBeforeInBlock(second);
}

static LogicalResult
solveFunction(func::FuncOp func, const CEGARSolverOptions &options,
              const Summaries &summaries, const CopyFreeCallees &copyFree,
              SliceConflictOracle &oracle, CEGARSolverStats &stats) {
  SmallVector<Edge> edges;
  gatherEdges(func, edges, options, summaries, copyFree);
  if (edges.empty())
    return success();
  DominanceInfo dominance(func);
  SmallVector<Value> readOnlyRoots;
  for (auto [i, arg] : llvm::enumerate(func.getArguments()))
    if (tensorValue(arg))
      if (auto writable = func.getArgAttrOfType<BoolAttr>(
              i, mlir::bufferization::BufferizationDialect::kWritableAttrName))
        if (!writable.getValue())
          readOnlyRoots.push_back(arg);
  func.walk([&](Operation *op) {
    if (auto toTensor = dyn_cast<mlir::bufferization::ToTensorOp>(op)) {
      if (!toTensor.getWritable())
        readOnlyRoots.push_back(toTensor.getResult());
    } else if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      if (tensorValue(constant.getResult()))
        readOnlyRoots.push_back(constant.getResult());
    }
  });
  SmallVector<Cut> cuts;
  bool converged = false;
  for (unsigned round = 0; round < options.maxRounds; ++round) {
    ++stats.totalCegarRounds;
    bool changed = false;
    // A cuttable write connects the previous tensor value to its new version.
    // Examine reads only after the write; the oracle handles loop-carried
    // iterations, slices and disjoint branch guards.
    SmallVector<OpOperand *> reads;
    func.walk([&](Operation *op) {
      if (op->getDialect() && op->getDialect()->getNamespace() == "annotation")
        return;
      // Region forwarding is aliasing, not a memory read. Counting a loop
      // init as a read inside the loop creates a spurious cross-iteration RaW
      // cut even when every inserted row is disjoint.
      if (isa<BranchOpInterface, arith::SelectOp, scf::ForOp, scf::IfOp,
              scf::WhileOp, scf::ConditionOp, scf::YieldOp, scope::ReturnOp,
              tensor::ExtractSliceOp, tensor::ExpandShapeOp,
              tensor::CollapseShapeOp, tensor::CastOp, tensor::BitcastOp>(op))
        return;
      for (OpOperand &operand : op->getOpOperands()) {
        if (!tensorValue(operand.get()))
          continue;
        if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
          if (dps.isDpsInit(&operand))
            continue;
        }
        if (auto transfer = dyn_cast<vector::TransferWriteOp>(op))
          if (&operand == &transfer.getSourceMutable())
            continue;
        if (auto insert = dyn_cast<tensor::InsertSliceOp>(op))
          if (&operand == &insert.getDestMutable())
            continue;
        if (auto insert = dyn_cast<tensor::InsertOp>(op))
          if (&operand == &insert.getDestMutable())
            continue;
        reads.push_back(&operand);
      }
    });
    for (unsigned w = 0; w < edges.size(); ++w) {
      const Edge &edge = edges[w];
      if (!edge.active || edge.shortCircuit || !edge.operand)
        continue;
      Operation *writer = edge.operand->getOwner();
      if (isa<BranchOpInterface, scf::YieldOp, scf::ForOp, scf::IfOp,
              scf::WhileOp, scf::ConditionOp>(writer))
        continue;
      for (Value root : readOnlyRoots) {
        Cut path = shortestPath(root, edge.from, edges);
        if (root != edge.from && path.empty())
          continue;
        path.push_back(w);
        if (addCut(cuts, path)) {
          ++stats.rawCutsAdded;
          changed = true;
        }
      }
      for (OpOperand *read : reads) {
        // An empty tensor has no old contents to preserve for ordinary RaW.
        if (read->get().getDefiningOp<tensor::EmptyOp>())
          continue;
        // A call's formal read/write pairs are checked below using the
        // callee's access geometry. The local slice oracle cannot relate two
        // distinct actual operands of the same call and would add a false cut.
        if (read == edge.operand ||
            (read->getOwner() == writer && isa<func::CallOp>(writer)) ||
            (read->getOwner() == writer &&
             isDeclaredInPlaceCustomRead(writer, read, edge.operand) &&
             read->get() == edge.operand->get()) ||
            (read->getOwner() == writer &&
             isInPlaceSafeElementwise(writer, read, edge.operand)) ||
            oracle.areMutuallyExclusive(read->getOwner(), writer) ||
            isForwardSSAProducer(edge.to, read, writer, dominance, edges))
          continue;
        Cut path = shortestPath(read->get(), edge.to, edges);
        if (path.empty() && read->get() != edge.to)
          continue;
        if (path.empty()) {
          // A direct alias of the old value is protected by the writer's
          // own cuttable in-place edge.
          if (read->get() != edge.from)
            continue;
          path.push_back(w);
        }
        // A DPS write may target a slice while the read uses its enclosing
        // tensor. Let the oracle compose both accesses to their actual root;
        // forcing the slice operand as root loses its row offsets.
        ConflictResult result =
            oracle.checkSliceRaWConflict(read, edge.operand, dominance);
        if (result != ConflictResult::NoConflict && addCut(cuts, path)) {
          ++stats.rawCutsAdded;
          changed = true;
        }
      }
    }
    func.walk([&](func::CallOp call) {
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      auto found = summaries.find(callee);
      if (found == summaries.end())
        return;
      const CalleeSummary &summary = found->second;
      for (unsigned r = 0; r < call.getNumOperands() && r < summary.read.size();
           ++r) {
        if (!summary.read[r] || !tensorValue(call.getOperand(r)))
          continue;
        for (unsigned w = 0;
             w < call.getNumOperands() && w < summary.written.size(); ++w) {
          if (!summary.written[w] || !tensorValue(call.getOperand(w)))
            continue;
          Value read = call.getOperand(r), write = call.getOperand(w);
          if (r == w) {
            // A single argument is read then written by one call. It needs
            // protection only when an older value survives into a later loop
            // iteration; a fresh local tensor or a loop iter_arg does not.
            auto loop = call->getParentOfType<scf::ForOp>();
            if (!loop)
              continue;
            if (auto arg = dyn_cast<BlockArgument>(read)) {
              if (isa<scf::ForOp>(arg.getOwner()->getParentOp()))
                continue;
            }
            Operation *def = read.getDefiningOp();
            if (def && (def == loop.getOperation() || loop->isAncestor(def)))
              continue;
          }
          Cut path = shortestPath(read, write, edges);
          if (path.empty() && read != write)
            continue;
          // The callee oracle assumes the two formal arguments have identical
          // origins and zero relative view offset. Different extract_slice
          // views of one active root must conservatively remain conflicting.
          if (read.getType() == write.getType() && identicalView(read, write) &&
              oracle.checkCalleeArgsRaWConflict(callee, r, w) ==
                  ConflictResult::NoConflict)
            continue;
          for (unsigned e = 0; e < edges.size(); ++e)
            if (edges[e].active && edges[e].operand == &call->getOpOperand(w)) {
              path.push_back(e);
              break;
            }
          if (addCut(cuts, path)) {
            ++stats.rawCutsAdded;
            changed = true;
          }
        }
      }
    });
    for (unsigned i = 0; i < edges.size(); ++i) {
      const Edge &candidate = edges[i];
      if (!candidate.active || !candidate.shortCircuit)
        continue;
      auto empty = candidate.empty;
      auto insert = candidate.insert;
      Value dest = insert.getDest();
      bool safe = canShortCircuitAt(empty, insert, dominance);
      bool inPlaceDest = false;
      for (const Edge &edge : edges)
        if (edge.operand == &insert.getDestMutable())
          inPlaceDest |= edge.active;
      safe &= inPlaceDest;
      for (Value root : readOnlyRoots)
        if (root == dest || !shortestPath(root, dest, edges).empty())
          safe = false;
      DenseSet<Operation *> chainOps;
      Value source = insert.getSource();
      DenseSet<Value> visited;
      while (source != empty.getResult() && visited.insert(source).second) {
        auto *producer = source.getDefiningOp();
        auto dps = dyn_cast_or_null<DestinationStyleOpInterface>(producer);
        auto result = dyn_cast<OpResult>(source);
        if (!dps || !result)
          break;
        chainOps.insert(producer);
        OpOperand *init = dps.getTiedOpOperand(result);
        if (!init)
          break;
        source = init->get();
      }
      for (OpOperand *read : reads) {
        if (read == &insert.getSourceMutable() ||
            (read->get() != dest &&
             shortestPath(read->get(), dest, edges).empty()))
          continue;
        Operation *readOp = read->getOwner();
        if (isForwardSSAProducer(insert.getResult(), read, insert, dominance,
                                 edges) ||
            strictlyBeforeInAcyclicBlock(readOp, empty))
          continue;
        safe = false;
        break;
      }
      for (unsigned w = 0; w < edges.size(); ++w) {
        const Edge &other = edges[w];
        if (!other.active || w == i)
          continue;
        if (other.shortCircuit) {
          if (w < i &&
              (other.to == dest ||
               !shortestPath(other.to, dest, edges).empty()) &&
              !strictlyBeforeInAcyclicBlock(other.insert, empty) &&
              !strictlyBeforeInAcyclicBlock(insert, other.empty))
            safe = false;
          continue;
        }
        if (!other.operand)
          continue;
        Operation *writer = other.operand->getOwner();
        if (writer == insert || chainOps.contains(writer) ||
            isa<BranchOpInterface, scf::YieldOp, scf::ForOp, scf::IfOp,
                scf::WhileOp, scf::ConditionOp>(writer) ||
            (other.from != dest &&
             shortestPath(other.from, dest, edges).empty()))
          continue;
        if (!strictlyBeforeInAcyclicBlock(writer, empty) &&
            !strictlyBeforeInAcyclicBlock(insert, writer))
          safe = false;
      }
      if (!safe && addCut(cuts, Cut{i})) {
        ++stats.rawCutsAdded;
        changed = true;
      }
    }
    if (options.ubBudgetBytes > 0) {
      for (unsigned i = 0; i < edges.size(); ++i) {
        const Edge &edge = edges[i];
        if (!edge.active || !edge.shortCircuit)
          continue;
        // Binding an empty tensor to a destination extends its live interval
        // to the producer. Charge both buffers at the producer as a safe upper
        // bound when exact liveness is unavailable.
        int64_t peak = bytes(edge.from) + bytes(edge.to);
        if (peak > options.ubBudgetBytes && addCut(cuts, Cut{i})) {
          ++stats.capacityCutsAdded;
          ++stats.shortCircuitsRejectedForUB;
          changed = true;
        }
      }
    }
    if (!changed) {
      converged = true;
      break;
    }
    SmallVector<unsigned> cut =
        solveComponents(edges, cuts, options.exactEdgeLimit, stats, round == 0);
    for (unsigned i = 0; i < edges.size(); ++i)
      edges[i].active = !llvm::is_contained(cut, i);
  }
  if (!converged)
    return func.emitError(
               "CEGAR copy solver did not converge within maxRounds"),
           failure();
  IRRewriter rewriter(func.getContext());
  for (Edge &edge : edges) {
    if (!edge.shortCircuit || !edge.active)
      continue;
    // extract_slice has precisely the destination subview. Keep insert_slice:
    // its result represents the entire destination after the update.
    auto insert = edge.insert;
    auto empty = edge.empty;
    if (!insert || !empty || !empty->hasOneUse())
      continue;
    if (!canShortCircuitAt(empty, insert, dominance))
      continue;
    rewriter.setInsertionPoint(empty);
    auto slice = rewriter.create<tensor::ExtractSliceOp>(
        empty.getLoc(), cast<RankedTensorType>(empty.getResult().getType()),
        insert.getDest(), insert.getMixedOffsets(), insert.getMixedSizes(),
        insert.getMixedStrides());
    rewriter.replaceOp(empty, slice.getResult());
    ++stats.shortCircuitsApplied;
  }
  for (Edge &edge : edges)
    if (!edge.active && !edge.shortCircuit)
      materializeCut(edge, rewriter, stats);
  return success();
}

static bool isSafeToEraseDeadTensorWrite(Operation *op) {
  bool safe = true;
  op->walk([&](Operation *nested) {
    if (!safe)
      return;
    if (nested != op &&
        isa<linalg::YieldOp, scf::YieldOp, scf::ConditionOp, scope::ReturnOp>(
            nested))
      return;
    auto effects = dyn_cast<MemoryEffectOpInterface>(nested);
    if (!effects) {
      safe = false;
      return;
    }
    SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>> instances;
    effects.getEffects(instances);
    for (const auto &instance : instances) {
      if (isa<MemoryEffects::Read>(instance.getEffect()))
        continue;
      Value affected = instance.getValue();
      if (!affected || !isa<TensorType>(affected.getType())) {
        safe = false;
        return;
      }
    }
  });
  return safe;
}

static void eraseDeadTensorWrites(ModuleOp module) {
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<Operation *> dead;
    module.walk([&](Operation *op) {
      if (auto write = dyn_cast<vector::TransferWriteOp>(op)) {
        // A tensor transfer_write with an unused result has no observable
        // write.
        if (write->getNumResults() == 1 &&
            isa<TensorType>(write->getResult(0).getType()) &&
            write->getResult(0).use_empty())
          dead.push_back(op);
        return;
      }
      if (auto empty = dyn_cast<tensor::EmptyOp>(op)) {
        if (empty.getResult().use_empty())
          dead.push_back(op);
        return;
      }
      auto dps = dyn_cast<DestinationStyleOpInterface>(op);
      if (!dps || isa<hivm::LoadOp, hivm::StoreOp, hivm::CopyOp>(op) ||
          op->getNumResults() == 0)
        return;
      if (llvm::all_of(op->getResults(),
                       [](Value result) {
                         return isa<TensorType>(result.getType()) &&
                                result.use_empty();
                       }) &&
          llvm::all_of(
              dps.getDpsInits(),
              [](Value init) { return isa<TensorType>(init.getType()); }) &&
          isSafeToEraseDeadTensorWrite(op))
        dead.push_back(op);
    });
    for (Operation *op : llvm::reverse(dead)) {
      op->erase();
      changed = true;
    }
  }
}

static void normalizeMixedTensorDpsInputs(ModuleOp module) {
  OpBuilder builder(module.getContext());
  module.walk([&](Operation *op) {
    auto dps = dyn_cast<DestinationStyleOpInterface>(op);
    if (!dps || !op->getName().getStringRef().starts_with("hivm.hir.v") ||
        op->getNumResults() == 0 ||
        !llvm::all_of(dps.getDpsInits(), [](Value init) {
          return isa<TensorType>(init.getType());
        }))
      return;
    DenseMap<Value, Value> memToTensor;
    for (OpOperand *input : dps.getDpsInputOperands()) {
      Value mem = input->get();
      auto type = dyn_cast<MemRefType>(mem.getType());
      if (!type)
        continue;
      Value &tensor = memToTensor[mem];
      if (!tensor) {
        builder.setInsertionPoint(op);
        auto tensorType =
            RankedTensorType::get(type.getShape(), type.getElementType());
        tensor = builder.create<mlir::bufferization::ToTensorOp>(
            op->getLoc(), tensorType, mem, /*restrict=*/true,
            /*writable=*/false);
      }
      input->set(tensor);
    }
  });
}
} // namespace

CEGARBufferizeSolver::CEGARBufferizeSolver(CEGARSolverOptions opts)
    : options(opts) {}

LogicalResult CEGARBufferizeSolver::run(ModuleOp module,
                                        CEGARSolverStats *outStats) {
  CEGARSolverStats stats;
  eraseDeadTensorWrites(module);
  if (failed(bridgeToTensor(module, stats)))
    return failure();
  normalizeMixedTensorDpsInputs(module);
  SliceConflictOracle oracle({options.enablePresburger, 16});
  // Reverse postorder of the call DAG: every known callee is processed before
  // its callers; recursion is conservatively left to OneShot analysis.
  DenseMap<StringRef, func::FuncOp> funcs;
  for (auto func : module.getOps<func::FuncOp>())
    funcs[func.getSymName()] = func;
  DenseSet<Operation *> visited, visiting;
  SmallVector<func::FuncOp> order;
  auto visit = [&](auto &&self, func::FuncOp func) -> void {
    if (!visited.insert(func).second)
      return;
    visiting.insert(func);
    func.walk([&](func::CallOp call) {
      auto found = funcs.find(call.getCallee());
      if (found != funcs.end() && !visiting.contains(found->second))
        self(self, found->second);
    });
    visiting.erase(func);
    order.push_back(func);
  };
  for (auto func : module.getOps<func::FuncOp>())
    visit(visit, func);
  Summaries summaries;
  for (auto func : order)
    summaries[func] = summarize(func, summaries);
  CopyFreeCallees copyFree;
  for (auto func : order) {
    if (func.isExternal())
      continue;
    unsigned before = stats.copiesInserted;
    if (failed(
            solveFunction(func, options, summaries, copyFree, oracle, stats)))
      return failure();
    copyFree[func] = stats.copiesInserted == before;
  }
  stats.oracleStats = oracle.getStats();
  if (outStats)
    *outStats = stats;
  return success();
}
} // namespace bishengir::bufferization
