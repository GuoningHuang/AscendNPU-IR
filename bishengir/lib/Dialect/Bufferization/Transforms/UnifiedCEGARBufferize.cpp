//===- UnifiedCEGARBufferize.cpp - Unified module bufferization --------===//
#include "bishengir/Dialect/Bufferization/Transforms/CEGARBufferizeSolver.h"
#include "bishengir/Dialect/Bufferization/Transforms/InterproceduralLayoutInference.h"
#include "bishengir/Dialect/Bufferization/Transforms/Passes.h"
#include "bishengir/Dialect/HACC/Targets/NPUTargetSpecUtils.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotModuleBufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

namespace bishengir::bufferization {
using namespace mlir;
#define GEN_PASS_DEF_UNIFIEDCEGARBUFFERIZE
#include "bishengir/Dialect/Bufferization/Transforms/Passes.h.inc"

namespace {
static void normalizeMultiReturnFunctions(ModuleOp module) {
  for (func::FuncOp func : module.getOps<func::FuncOp>()) {
    if (func.isExternal())
      continue;
    SmallVector<func::ReturnOp> returns;
    func.walk([&](func::ReturnOp op) { returns.push_back(op); });
    if (returns.size() < 2)
      continue;
    Block *exit = &func.getBody().emplaceBlock();
    for (Type type : func.getResultTypes())
      exit->addArgument(type, func.getLoc());
    OpBuilder builder(func.getContext());
    builder.setInsertionPointToEnd(exit);
    builder.create<func::ReturnOp>(func.getLoc(), exit->getArguments());
    for (func::ReturnOp ret : returns) {
      builder.setInsertionPoint(ret);
      builder.create<cf::BranchOp>(ret.getLoc(), exit, ret.getOperands());
      ret.erase();
    }
  }
}

static Value canonicalBuffer(Value value, unsigned depth = 0);

static Value equivalentCallArgument(Value result, unsigned depth) {
  if (depth >= 32)
    return {};
  auto call = result.getDefiningOp<func::CallOp>();
  if (!call)
    return {};
  auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      call, call.getCalleeAttr());
  if (!callee || callee.isExternal())
    return {};
  unsigned resultIndex = cast<OpResult>(result).getResultNumber();
  unsigned alias = callee.getNumArguments();
  bool hasReturn = false, equivalent = true;
  callee.walk([&](func::ReturnOp ret) {
    hasReturn = true;
    if (resultIndex >= ret.getNumOperands()) {
      equivalent = false;
      return;
    }
    Value returned = canonicalBuffer(ret.getOperand(resultIndex), depth + 1);
    auto argument = dyn_cast<BlockArgument>(returned);
    if (!argument || argument.getOwner() != &callee.front() ||
        argument.getArgNumber() >= call.getNumOperands()) {
      equivalent = false;
      return;
    }
    if (alias == callee.getNumArguments())
      alias = argument.getArgNumber();
    else if (alias != argument.getArgNumber())
      equivalent = false;
  });
  return hasReturn && equivalent && alias < call.getNumOperands()
             ? call.getOperand(alias)
             : Value();
}

static Value canonicalBuffer(Value value, unsigned depth) {
  // Follow operations proven to preserve the underlying allocation. Calls
  // qualify only when every callee return resolves to the same argument.
  for (; depth < 32; ++depth) {
    if (auto cast = value.getDefiningOp<memref::CastOp>()) {
      value = cast.getSource();
      continue;
    }
    if (auto collapse = value.getDefiningOp<memref::CollapseShapeOp>()) {
      Value input = canonicalBuffer(collapse.getSrc(), depth + 1);
      if (auto expand = input.getDefiningOp<memref::ExpandShapeOp>()) {
        if (collapse.getReassociation() == expand.getReassociation() &&
            collapse.getResult().getType() == expand.getSrc().getType()) {
          value = expand.getSrc();
          continue;
        }
      }
    }
    if (Value input = equivalentCallArgument(value, depth + 1)) {
      value = input;
      continue;
    }
    if (auto loop = value.getDefiningOp<scf::ForOp>()) {
      unsigned i = cast<OpResult>(value).getResultNumber();
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      if (i < yield.getNumOperands() &&
          yield.getOperand(i) == loop.getRegionIterArgs()[i]) {
        value = loop.getInitArgs()[i];
        continue;
      }
    }
    break;
  }
  return value;
}

static bool sameView(Value lhs, Value rhs) {
  lhs = canonicalBuffer(lhs);
  rhs = canonicalBuffer(rhs);
  if (lhs == rhs)
    return true;
  auto a = lhs.getDefiningOp<memref::SubViewOp>();
  auto b = rhs.getDefiningOp<memref::SubViewOp>();
  return a && b &&
         canonicalBuffer(a.getSource()) == canonicalBuffer(b.getSource()) &&
         llvm::equal(a.getMixedOffsets(), b.getMixedOffsets()) &&
         llvm::equal(a.getMixedSizes(), b.getMixedSizes()) &&
         llvm::equal(a.getMixedStrides(), b.getMixedStrides());
}

static unsigned cleanupCopies(ModuleOp module) {
  SmallVector<memref::CopyOp> redundant;
  module.walk([&](memref::CopyOp op) {
    if (sameView(op.getSource(), op.getTarget()))
      redundant.push_back(op);
  });
  for (auto copy : redundant)
    copy.erase();
  // Erase subviews/casts made dead by eliminating equivalent copies.
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<Operation *> dead;
    module.walk([&](Operation *op) {
      if (isa<memref::SubViewOp, memref::CastOp>(op) &&
          llvm::all_of(op->getResults(),
                       [](Value result) { return result.use_empty(); }))
        dead.push_back(op);
    });
    for (Operation *op : llvm::reverse(dead)) {
      if (llvm::all_of(op->getResults(),
                       [](Value result) { return result.use_empty(); })) {
        op->erase();
        changed = true;
      }
    }
  }
  return redundant.size();
}

constexpr int64_t kDefaultUBBudgetBytes = 253952;

static FailureOr<int64_t> resolveUBBudget(ModuleOp module,
                                          int64_t overrideBytes,
                                          StringRef fallbackTarget) {
  if (overrideBytes >= 0)
    return overrideBytes;

  auto target = hacc::utils::getTargetDevice(module).value_or(
      hacc::TargetDevice::Unknown);
  if (target == hacc::TargetDevice::Unknown)
    target = hacc::symbolizeTargetDeviceEnum(fallbackTarget);
  auto targetSpec = hacc::lookupTargetSpec(target);
  int64_t ubBits =
      targetSpec ? (*targetSpec)->UbSize : kDefaultUBBudgetBytes * 8;
  int64_t cacheBits = targetSpec ? (*targetSpec)->MinimalDCacheSize : 0;

  // Attached device specifications may customize individual table entries.
  if (auto spec = hacc::utils::getNPUTargetSpec(module); spec && *spec) {
    if (auto entry = spec->getSpecForIdentifierEnum(hacc::DeviceSpec::UB_SIZE))
      ubBits = hacc::utils::getIntegerSpecValue(entry);
    if (auto entry = spec->getSpecForIdentifierEnum(
            hacc::DeviceSpec::MINIMAL_D_CACHE_SIZE))
      cacheBits = hacc::utils::getIntegerSpecValue(entry);
  }

  // The solver shares one budget across functions. Reserve the cache if any
  // MIX/SIMT function uses it, including for a standalone device spec.
  if ((target == hacc::TargetDevice::Unknown ||
       hacc::utils::isRegBasedArch(target)) &&
      cacheBits > 0 &&
      llvm::any_of(module.getOps<func::FuncOp>(), [](func::FuncOp func) {
        auto mode =
            func->getAttrOfType<hivm::VFModeAttr>(hivm::VFModeAttr::name);
        return mode && (mode.getValue() == hivm::VFMode::MIX ||
                        mode.getValue() == hivm::VFMode::SIMT);
      })) {
    if (cacheBits >= ubBits)
      return module.emitError(
                 "data cache reservation exhausts the unified buffer"),
             failure();
    ubBits -= cacheBits;
  }
  if (ubBits < 8)
    return module.emitError("unified buffer capacity is less than one byte"),
           failure();
  return ubBits / 8;
}

struct UnifiedCEGARBufferizePass
    : impl::UnifiedCEGARBufferizeBase<UnifiedCEGARBufferizePass> {
  using UnifiedCEGARBufferizeBase::UnifiedCEGARBufferizeBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto budget =
        resolveUBBudget(module, ubBudgetBytes, fallbackTarget.getValue());
    if (failed(budget))
      return signalPassFailure();
    CEGARSolverOptions solverOptions;
    solverOptions.enforcePlanMemoryReuse = enforcePlanMemoryReuse;
    solverOptions.enableShortCircuiting = enableShortCircuiting;
    solverOptions.ubBudgetBytes = *budget;
    solverOptions.maxRounds = cegarMaxRounds;
    solverOptions.exactEdgeLimit = cegarExactEdgeLimit;
    CEGARSolverStats solverStats;
    if (failed(CEGARBufferizeSolver(solverOptions).run(module, &solverStats)))
      return signalPassFailure();

    LayoutInferenceStats layoutStats{};
    if (enableLayoutInference) {
      LayoutInferenceOptions layoutOptions;
      layoutOptions.maxClonesPerFunc = maxClonesPerFunc;
      if (failed(runInterproceduralLayoutInference(module, layoutOptions,
                                                   &layoutStats)))
        return signalPassFailure();
    }

    normalizeMultiReturnFunctions(module);

    mlir::bufferization::OneShotBufferizationOptions opt;
    opt.bufferizeFunctionBoundaries = true;
    opt.enforceAliasingInvariants = enforcePlanMemoryReuse;
    opt.allowReturnAllocsFromLoops = allowReturnAllocsFromLoops;
    opt.allowUnknownOps = allowUnknownOps;
    opt.setFunctionBoundaryTypeConversion(
        enableLayoutInference
            ? mlir::bufferization::LayoutMapOption::InferLayoutMap
            : mlir::bufferization::LayoutMapOption::IdentityLayoutMap);
    opt.inferFunctionResultLayout = enableLayoutInference;
    opt.unknownTypeConverterFn =
        [](Value value, Attribute memorySpace,
           const mlir::bufferization::BufferizationOptions &)
        -> BaseMemRefType {
      return mlir::bufferization::getMemRefTypeWithStaticIdentityLayout(
          cast<TensorType>(value.getType()), memorySpace);
    };
    mlir::bufferization::BufferizationStatistics bufferStats;
    if (failed(
            mlir::bufferization::bufferizeModuleOp(module, opt, &bufferStats)))
      return signalPassFailure();
    if (failed(mlir::bufferization::dropEquivalentBufferResults(module)))
      return signalPassFailure();
    unsigned selfCopies = cleanupCopies(module);
    if (printStats)
      llvm::errs() << "unified-cegar-bufferize: components="
                   << solverStats.componentsSolved
                   << " rounds=" << solverStats.totalCegarRounds
                   << " raw-cuts=" << solverStats.rawCutsAdded
                   << " capacity-cuts=" << solverStats.capacityCutsAdded
                   << " copies=" << solverStats.copiesInserted
                   << " short-circuits=" << solverStats.shortCircuitsApplied
                   << " clones=" << layoutStats.funcsCloned
                   << " allocs=" << bufferStats.numBufferAlloc
                   << " self-copies-removed=" << selfCopies
                   << " ub-budget=" << *budget << '\n';
  }
};
} // namespace

std::unique_ptr<mlir::Pass> createUnifiedCEGARBufferizePass() {
  return std::make_unique<UnifiedCEGARBufferizePass>();
}

std::unique_ptr<mlir::Pass>
createUnifiedCEGARBufferizePass(const UnifiedCEGARBufferizeOptions &options) {
  return std::make_unique<UnifiedCEGARBufferizePass>(options);
}
} // namespace bishengir::bufferization
