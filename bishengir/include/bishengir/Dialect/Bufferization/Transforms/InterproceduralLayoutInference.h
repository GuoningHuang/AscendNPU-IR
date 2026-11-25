//===- InterproceduralLayoutInference.h ------------------------*- C++ -*-===//
#ifndef BISHENGIR_DIALECT_BUFFERIZATION_TRANSFORMS_INTERPROCEDURALLAYOUTINFERENCE_H
#define BISHENGIR_DIALECT_BUFFERIZATION_TRANSFORMS_INTERPROCEDURALLAYOUTINFERENCE_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"

namespace bishengir::bufferization {

/// Internal layout contract consumed by the BiShengIR FuncOp bufferizer.
inline constexpr llvm::StringLiteral kBiShengIRBufferLayoutAttrName =
    "bishengir.buffer_layout";

struct LayoutInferenceOptions {
  bool enableSelectiveCloning = true;
  unsigned maxClonesPerFunc = 4;
  bool cloneOnStrideDegradation = true;
};

struct LayoutInferenceStats {
  unsigned funcsAnalyzed = 0;
  unsigned argsInferredStatic = 0;
  unsigned argsInferredPartialDynamic = 0;
  unsigned argsInferredFullyDynamic = 0;
  unsigned funcsCloned = 0;
  unsigned callSitesMerged = 0;
};

/// Infer tensor argument layouts from the call DAG and specialize callees only
/// when merging call sites loses hardware-relevant constant strides/offsets.
/// Recursive call graphs are rejected before any symbols are modified.
mlir::LogicalResult
runInterproceduralLayoutInference(mlir::ModuleOp moduleOp,
                                  const LayoutInferenceOptions &opts,
                                  LayoutInferenceStats *stats = nullptr);

} // namespace bishengir::bufferization

#endif // BISHENGIR_DIALECT_BUFFERIZATION_TRANSFORMS_INTERPROCEDURALLAYOUTINFERENCE_H
