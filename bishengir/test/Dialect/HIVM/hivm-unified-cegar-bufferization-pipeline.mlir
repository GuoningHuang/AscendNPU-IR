// RUN: bishengir-opt %s --hivm-bufferization-pipeline="target=Ascend950PR_9579" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEGACY --implicit-check-not=unified-cegar-bufferize
// RUN: bishengir-opt %s --hivm-v2-pipeline="target=Ascend950PR_9579" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEGACY --implicit-check-not=unified-cegar-bufferize
// RUN: bishengir-opt %s --lower-hivm-pipeline="target=Ascend950PR_9579" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEGACY --implicit-check-not=unified-cegar-bufferize
// RUN: bishengir-opt %s --optimize-hivm-pipeline="target=Ascend910B1" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEGACY --implicit-check-not=unified-cegar-bufferize
// RUN: bishengir-opt %s --hivm-bufferization-pipeline="target=Ascend950PR_9579 enable-unified-cegar-bufferize=true" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=CEGAR --implicit-check-not=fold-slice-into-scf-for --implicit-check-not=normalize-to-tensor --implicit-check-not=tensor-copy-insertion --implicit-check-not=inline-func-to-scope --implicit-check-not=outline-scope --implicit-check-not=bufferize-module-op
// RUN: bishengir-opt %s --hivm-v2-pipeline="target=Ascend950PR_9579 enable-unified-cegar-bufferize=true" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=CEGAR --implicit-check-not=fold-slice-into-scf-for --implicit-check-not=normalize-to-tensor --implicit-check-not=tensor-copy-insertion --implicit-check-not=inline-func-to-scope --implicit-check-not=outline-scope --implicit-check-not=bufferize-module-op
// RUN: bishengir-opt %s --lower-hivm-pipeline="target=Ascend950PR_9579 enable-unified-cegar-bufferize=true" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=CEGAR --implicit-check-not=fold-slice-into-scf-for --implicit-check-not=normalize-to-tensor --implicit-check-not=tensor-copy-insertion --implicit-check-not=inline-func-to-scope --implicit-check-not=outline-scope --implicit-check-not=bufferize-module-op
// RUN: bishengir-opt %s --optimize-hivm-pipeline="target=Ascend910B1 enable-unified-cegar-bufferize=true" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=CEGAR --implicit-check-not=fold-slice-into-scf-for --implicit-check-not=normalize-to-tensor --implicit-check-not=tensor-copy-insertion --implicit-check-not=inline-func-to-scope --implicit-check-not=outline-scope --implicit-check-not=bufferize-module-op
// RUN: bishengir-opt %s --hivm-bufferization-pipeline="target=Ascend950PR_9579 enable-unified-cegar-bufferize=true" | FileCheck %s --check-prefix=BUFFERIZED --implicit-check-not=memref.copy --implicit-check-not=tensor.empty --implicit-check-not=tensor.extract_slice --implicit-check-not=tensor.insert_slice --implicit-check-not=bufferization.to_tensor --implicit-check-not=bufferization.materialize_in_destination
// RUN: bishengir-opt %s --hivm-v2-pipeline="target=Ascend950PR_9579 enable-unified-cegar-bufferize=true" --mlir-print-ir-before=hivm-v2-split-kernel 2>&1 | FileCheck %s --check-prefix=FULL --implicit-check-not=tensor.empty --implicit-check-not=bufferization.to_tensor

// LEGACY: tensor-copy-insertion
// LEGACY: bufferize-module-op
// CEGAR: unified-cegar-bufferize
// BUFFERIZED-LABEL: func.func @exported(
// BUFFERIZED-SAME: memref<16x16xf32>
// BUFFERIZED: hivm.hir.vexp ins({{.*}}memref<16x16xf32>
// BUFFERIZED: hivm.hir.mmadL1
// BUFFERIZED: return
// FULL: IR Dump Before V2SplitKernel (hivm-v2-split-kernel)
// FULL: hivm.hir.mmadL1
// FULL: func.func @exported_mix_aic
// FULL: hivm.hir.pointer_cast
// FULL: hivm.hir.mmadL1
// FULL: hivm.hir.sync_block_set
// FULL: func.func @exported_mix_aiv
// FULL: call @exported_fused_
// FULL: hivm.hir.sync_block_wait

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @exported(%lhs_mem: memref<16x16xf32>, %rhs_mem: memref<16x16xf16>, %dst: memref<16x16xf32>)
      attributes {export_device, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    %lhs = bufferization.to_tensor %lhs_mem restrict : memref<16x16xf32>
    %rhs = bufferization.to_tensor %rhs_mem restrict : memref<16x16xf16>
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %exp_out = tensor.empty() : tensor<16x16xf32>
    %exp = hivm.hir.vexp ins(%lhs : tensor<16x16xf32>) outs(%exp_out : tensor<16x16xf32>) -> tensor<16x16xf32>
    %cast_out = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast ins(%exp : tensor<16x16xf32>) outs(%cast_out : tensor<16x16xf16>) -> tensor<16x16xf16>
    %out = tensor.empty() : tensor<16x16xf32>
    %result = hivm.hir.mmadL1 {already_set_real_mkn}
        ins(%cast, %rhs, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%out : tensor<16x16xf32>) -> tensor<16x16xf32>
    bufferization.materialize_in_destination %result in writable %dst : (tensor<16x16xf32>, memref<16x16xf32>) -> ()
    return
  }
}
