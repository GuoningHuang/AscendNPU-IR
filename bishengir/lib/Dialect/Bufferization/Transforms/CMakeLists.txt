add_bishengir_dialect_library(BiShengIRBufferizationTransforms
  BufferizationTilingInterfaceImpl.cpp
  BufferizeModuleOp.cpp
  CEGARBufferizeSolver.cpp
  FuncBufferizableOpInterfaceImpl.cpp
  InterproceduralLayoutInference.cpp
  SliceConflictOracle.cpp
  UnifiedCEGARBufferize.cpp
  NormalizeToTensorOp.cpp
  TensorCopyInsertion.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/bishengir/Dialect/Bufferization/Transforms

  DEPENDS
  BiShengIRBufferizationTransformsIncGen
  BiShengIRNPUTargetSpecIncGen

  LINK_LIBS PUBLIC
  BiShengIRDialectUtils
  BiShengIRHACCUtils
  BiShengIRHIVMDialect
  BiShengIRMemRefExtDialect
  BiShengIRScopeDialect
  MLIRAffineDialect
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRPresburger
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRTilingInterface
  MLIRVectorDialect
)
