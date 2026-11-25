//===- SliceConflictOracle.h - Conservative slice RaW verifier -*- C++ -*-===//
#ifndef BISHENGIR_DIALECT_BUFFERIZATION_TRANSFORMS_SLICECONFLICTORACLE_H
#define BISHENGIR_DIALECT_BUFFERIZATION_TRANSFORMS_SLICECONFLICTORACLE_H

#include "llvm/ADT/DenseMap.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Value.h"

namespace bishengir::bufferization {

struct SliceConflictOracleOptions {
  bool enablePresburger = true;
  unsigned maxPresburgerDims = 16;
};

// UnknownFallback must be treated as a conflict by callers placing copies.
enum class ConflictResult { NoConflict, Conflict, UnknownFallback };

struct SliceOracleStats {
  unsigned tier0Resolved = 0;
  unsigned tier1Resolved = 0;
  unsigned tier2PresburgerResolved = 0;
  unsigned cacheHits = 0;
  unsigned fallbacks = 0;
};

class SliceConflictOracle {
public:
  explicit SliceConflictOracle(SliceConflictOracleOptions opts = {});
  ConflictResult checkSliceRaWConflict(mlir::OpOperand *uRead,
                                       mlir::OpOperand *uWrite,
                                       mlir::DominanceInfo &domInfo,
                                       mlir::Value sharedRoot = nullptr);
  ConflictResult checkCalleeArgsRaWConflict(mlir::func::FuncOp callee,
                                             unsigned readArgIdx,
                                             unsigned writeArgIdx);
  bool areMutuallyExclusive(mlir::Operation *a, mlir::Operation *b) const;
  const SliceOracleStats &getStats() const { return stats; }
  void resetStats() { stats = {}; }

private:
  SliceConflictOracleOptions options;
  SliceOracleStats stats;
  llvm::DenseMap<std::pair<mlir::OpOperand *, mlir::OpOperand *>, ConflictResult>
      memoCache;
};

} // namespace bishengir::bufferization
#endif // BISHENGIR_DIALECT_BUFFERIZATION_TRANSFORMS_SLICECONFLICTORACLE_H
