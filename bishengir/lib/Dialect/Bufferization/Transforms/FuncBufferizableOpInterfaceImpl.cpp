//===- FuncBufferizableOpInterfaceImpl.cpp - Impl. of BufferizableOpInterface
//-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "bishengir/Dialect/Bufferization/Transforms/InterproceduralLayoutInference.h"
#include "bishengir/Dialect/Utils/OpInterfaceUtils.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/IR/UnstructuredControlFlow.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Dominance.h"

using namespace mlir;
using namespace mlir::bufferization;
using namespace mlir::bufferization::func_ext;
using namespace mlir::func;

static FuncOp getCalledFunction(func::CallOp callOp) {
  SymbolRefAttr sym =
      llvm::dyn_cast_if_present<SymbolRefAttr>(callOp.getCallableForCallee());
  if (!sym)
    return nullptr;
  return dyn_cast_or_null<FuncOp>(
      SymbolTable::lookupNearestSymbolFrom(callOp, sym));
}

static FuncOpAnalysisState getFuncOpAnalysisState(const AnalysisState &state,
                                                  FuncOp funcOp) {
  if (!isa<OneShotAnalysisState>(state))
    return FuncOpAnalysisState::NotAnalyzed;
  auto *funcState = static_cast<const OneShotAnalysisState &>(state)
                        .getExtension<FuncAnalysisState>();
  if (!funcState)
    return FuncOpAnalysisState::NotAnalyzed;
  const auto &analyzedFuncOps = funcState->analyzedFuncOps;
  auto it = analyzedFuncOps.find(funcOp);
  if (it == analyzedFuncOps.end())
    return FuncOpAnalysisState::NotAnalyzed;
  return it->second;
}

namespace CallOpInterfaceOverwriter {
static bool isNotConflicting(Operation *op, OpOperand *uRead, OpOperand *uWrite,
                             const AnalysisState &state) {
  /// Same callOp and different value are the preconditions to have no
  /// conflict. Because OpOperand can be read and written both.
  ///
  /// case:
  ///
  /// @test_vf(%arg: tensor<16xf32>) -> tensor<16xf32> {
  ///   %0 = read %arg : tensor<16xf32>
  ///   %1 = vadd %0, %cst
  ///   %2 = write %1 to %arg : tensor<16xf32>
  ///   return %2 : tensor<16xf32>
  ///  }

  /// @AIV (%arg0 = memref<16xf32>) {
  ///   %1 = vbrc %0 : tensor<16xf32>
  ///   for
  ///     %2 = call @test_vf(%1) {hivm.vector_function, no_inline} :
  ///     store %2 to %arg0 : memref<16xf32>
  ///   endfor
  ///  }

  /// def:vbrcOp, uRead:callOp OpOperand #0(%1), uWrite:callOp OpOperand #0(%1).
  /// In this case, we expect a RaW conflict because def is out of loop.
  /// But wouldCreateReadAfterWriteInterference will return noConflict. So we
  /// add extra check to make sure the uRead and uWrite are not the same value.

  if (uRead->getOwner() != uWrite->getOwner() || uRead->get() == uWrite->get())
    return false;

  func::CallOp callOp = cast<func::CallOp>(op);
  FuncOp funcOp = getCalledFunction(callOp);
  if (!funcOp)
    return false;

  if (getFuncOpAnalysisState(state, funcOp) != FuncOpAnalysisState::Analyzed)
    return false;

  auto readArg = funcOp.getArgument(uRead->getOperandNumber());
  auto writeArg = funcOp.getArgument(uWrite->getOperandNumber());
  DominanceInfo domInfo(funcOp);
  return !wouldCreateReadAfterWriteInterference(
      readArg, writeArg, domInfo,
      const_cast<OneShotAnalysisState &>(
          static_cast<const OneShotAnalysisState &>(state)));
}

static FailureOr<BaseMemRefType>
getBufferType(Operation *op, Value value, const BufferizationOptions &options,
              const SmallVector<Value> &invocationStack) {
  auto callOp = cast<func::CallOp>(op);
  FuncOp funcOp = getCalledFunction(callOp);
  assert(funcOp && "expected CallOp to a FuncOp");

  FunctionType funcType = funcOp.getFunctionType();
  Type resultType = funcType.getResult(cast<OpResult>(value).getResultNumber());
  if (auto memRefType = dyn_cast<BaseMemRefType>(resultType))
    return memRefType;

  // Outlined callees may still have tensor signatures when one-shot
  // bufferization resolves tensor copy conflicts inside enclosing loops.
  // Resolve the buffer type by following the equivalence chain through the
  // callee's body via the return operand.
  if (funcOp && !funcOp.isExternal()) {
    func::ReturnOp returnOp;
    for (Block &block : funcOp.getBody()) {
      if (auto candidate = dyn_cast<func::ReturnOp>(block.getTerminator())) {
        returnOp = candidate;
        break;
      }
    }
    if (returnOp) {
      Value returnVal =
          returnOp.getOperand(cast<OpResult>(value).getResultNumber());
      if (isa<TensorType>(returnVal.getType())) {
        SmallVector<Value> mutableStack(invocationStack);
        return bufferization::getBufferType(returnVal, options, mutableStack);
      }
    }
  }

  assert(isa<TensorType>(resultType) && "expected tensor result type");
  auto memSpace = options.defaultMemorySpaceFn(cast<TensorType>(resultType));
  if (!memSpace.has_value())
    return op->emitError("could not infer memory space");
  return getMemRefType(value, options, /*layout=*/{}, *memSpace);
}
} // namespace CallOpInterfaceOverwriter

namespace FuncOpInterfaceOverwriter {

/// Keep the function's explicit layout even when it is a StridedLayoutAttr.
/// Upstream LLVM 19 only looks up AffineMapAttr at this point.
static BaseMemRefType
getBufferizedFunctionArgType(FuncOp funcOp, int64_t index,
                             const BufferizationOptions &options) {
  auto tensorType = cast<TensorType>(funcOp.getFunctionType().getInput(index));
  BaseMemRefType bufferType = options.functionArgTypeConverterFn(
      tensorType, *options.defaultMemorySpaceFn(tensorType), funcOp, options);
  auto layoutAttr = funcOp.getArgAttrOfType<MemRefLayoutAttrInterface>(
      index, bishengir::bufferization::kBiShengIRBufferLayoutAttrName);
  if (!layoutAttr)
    layoutAttr = funcOp.getArgAttrOfType<MemRefLayoutAttrInterface>(
        index, BufferizationDialect::kBufferLayoutAttrName);
  if (!layoutAttr)
    return bufferType;

  auto rankedType = dyn_cast<MemRefType>(bufferType);
  assert(rankedType && "buffer layout not supported on unranked tensors");
  return MemRefType::get(rankedType.getShape(), rankedType.getElementType(),
                         layoutAttr, rankedType.getMemorySpace());
}

struct BlockArgumentFallback
    : public OpWithUnstructuredControlFlowBufferizableOpInterfaceExternalModel<
          BlockArgumentFallback, FuncOp> {};

static FailureOr<BaseMemRefType>
getBufferType(Operation *op, Value value, const BufferizationOptions &options,
              SmallVector<Value> &invocationStack) {
  auto funcOp = cast<FuncOp>(op);
  auto bbArg = cast<BlockArgument>(value);
  if (bbArg.getOwner() == &funcOp.getBody().front())
    return getBufferizedFunctionArgType(funcOp, bbArg.getArgNumber(), options);
  return BlockArgumentFallback().getBufferType(op, value, options,
                                                invocationStack);
}

/// Multi-block functions may terminate through multiple return blocks.
/// Their return operands are all converted by bufferize below.
static LogicalResult verifyAnalysis(Operation *op, const AnalysisState &state) {
  (void)state;
  auto funcOp = cast<FuncOp>(op);
  if (funcOp.isExternal())
    return success();
  for (Block &block : funcOp.getBody())
    if (isa<func::ReturnOp>(block.getTerminator()))
      return success();
  return op->emitOpError("expected at least one func.return");
}

/// Mirror the LLVM 19 FuncOp bufferization path so all function blocks and
/// returns are bufferized using the same argument layout as getBufferType.
static LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                               const BufferizationOptions &options) {
  auto funcOp = cast<FuncOp>(op);
  FunctionType funcType = funcOp.getFunctionType();
  SmallVector<Type> argTypes;
  for (auto [index, argType] : llvm::enumerate(funcType.getInputs())) {
    if (isa<TensorType>(argType))
      argTypes.push_back(getBufferizedFunctionArgType(funcOp, index, options));
    else
      argTypes.push_back(argType);
  }

  SmallVector<Type> retTypes;
  for (Type resultType : funcType.getResults()) {
    if (auto tensorType = dyn_cast<TensorType>(resultType)) {
      retTypes.push_back(options.functionArgTypeConverterFn(
          tensorType, *options.defaultMemorySpaceFn(tensorType), funcOp,
          options));
    } else {
      retTypes.push_back(resultType);
    }
  }
  auto newFuncType = FunctionType::get(op->getContext(), argTypes, retTypes);
  auto clearTemporaryLayouts = [&] {
    for (unsigned index = 0; index < funcType.getNumInputs(); ++index)
      funcOp.removeArgAttr(
          index, bishengir::bufferization::kBiShengIRBufferLayoutAttrName);
  };
  if (funcOp.isExternal()) {
    funcOp.setType(newFuncType);
    clearTemporaryLayouts();
    return success();
  }

  for (Block &block : funcOp.getBody())
    if (failed(bufferization::bufferizeBlockSignature(&block, rewriter,
                                                       options)))
      return failure();

  // A function may have more than one exit block.
  bool hasReturn = false;
  for (Block &block : funcOp.getBody()) {
    auto returnOp = dyn_cast<func::ReturnOp>(block.getTerminator());
    if (!returnOp)
      continue;
    hasReturn = true;
    assert(returnOp->getNumOperands() == retTypes.size() &&
           "incorrect number of return values");
    SmallVector<Value> returnValues;
    for (auto [returnVal, bufferizedType] :
         llvm::zip_equal(returnOp->getOperands(), retTypes)) {
      rewriter.setInsertionPoint(returnOp);
      if (!isa<TensorType>(returnVal.getType())) {
        returnValues.push_back(returnVal);
        continue;
      }
      returnValues.push_back(rewriter.create<bufferization::ToMemrefOp>(
          returnOp.getLoc(), bufferizedType, returnVal));
    }
    returnOp.getOperandsMutable().assign(returnValues);
  }
  if (!hasReturn)
    return op->emitOpError("expected at least one func.return");
  funcOp.setType(newFuncType);
  clearTemporaryLayouts();
  return success();
}

} // namespace FuncOpInterfaceOverwriter

RegisterOpInterfaceOverride(
    /*Op=*/func::FuncOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/getBufferType,
    /*Impl=*/&FuncOpInterfaceOverwriter::getBufferType);

RegisterOpInterfaceOverride(
    /*Op=*/func::FuncOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/verifyAnalysis,
    /*Impl=*/&FuncOpInterfaceOverwriter::verifyAnalysis);

RegisterOpInterfaceOverride(
    /*Op=*/func::FuncOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/bufferize,
    /*Impl=*/&FuncOpInterfaceOverwriter::bufferize);

RegisterOpInterfaceOverride(
    /*Op=*/func::CallOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/getBufferType,
    /*Impl=*/
    &CallOpInterfaceOverwriter::getBufferType);

RegisterOpInterfaceOverride(
    /*Op=*/func::CallOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/isNotConflicting,
    /*Impl=*/
    &CallOpInterfaceOverwriter::isNotConflicting);

void bishengir::bufferization::
    registerFuncBufferizableOpInterfaceExternalModels(
        mlir::DialectRegistry &registry) {}
