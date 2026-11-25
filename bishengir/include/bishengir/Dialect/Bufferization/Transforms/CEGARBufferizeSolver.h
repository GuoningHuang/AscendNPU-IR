//===- CEGARBufferizeSolver.h - Copy and capacity constraint solver -*- C++ -*-===//
#ifndef BISHENGIR_DIALECT_BUFFERIZATION_TRANSFORMS_CEGARBUFFERIZESOLVER_H
#define BISHENGIR_DIALECT_BUFFERIZATION_TRANSFORMS_CEGARBUFFERIZESOLVER_H

#include "bishengir/Dialect/Bufferization/Transforms/SliceConflictOracle.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include <cstdint>

namespace bishengir::bufferization {
struct CEGARSolverOptions {
  bool enforcePlanMemoryReuse = true;
  bool enableShortCircuiting = true;
  int64_t ubBudgetBytes = 253952;
  unsigned maxRounds = 16;
  unsigned exactEdgeLimit = 25;
  bool enablePresburger = true;
};

struct CEGARSolverStats {
  unsigned componentsSolved = 0;
  unsigned totalCegarRounds = 0;
  unsigned rawCutsAdded = 0;
  unsigned capacityCutsAdded = 0;
  unsigned copiesInserted = 0;
  unsigned shortCircuitsApplied = 0;
  unsigned shortCircuitsRejectedForUB = 0;
  unsigned toTensorWritesExposed = 0;
  SliceOracleStats oracleStats{};
};

class CEGARBufferizeSolver {
public:
  explicit CEGARBufferizeSolver(CEGARSolverOptions options = {});
  mlir::LogicalResult run(mlir::ModuleOp module, CEGARSolverStats *stats = nullptr);

private:
  CEGARSolverOptions options;
};
} // namespace bishengir::bufferization
#endif
