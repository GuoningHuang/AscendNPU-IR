// RUN: split-file %s %t
// RUN: bishengir-opt %t/empty.mlir --hivm-bufferization-pipeline="target=Ascend950PR_9579" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEGACY --implicit-check-not=unified-cegar-bufferize
// RUN: bishengir-opt %t/empty.mlir --hivm-v2-pipeline="target=Ascend950PR_9579" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEGACY --implicit-check-not=unified-cegar-bufferize
// RUN: bishengir-opt %t/empty.mlir --lower-hivm-pipeline="target=Ascend950PR_9579" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEGACY --implicit-check-not=unified-cegar-bufferize
// RUN: bishengir-opt %t/empty.mlir --hacc-append-device-spec=target=Ascend910B1 --optimize-hivm-pipeline="target=Ascend910B1" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEGACY --implicit-check-not=unified-cegar-bufferize
// RUN: bishengir-opt %t/empty.mlir --hivm-bufferization-pipeline="target=Ascend950PR_9579 enable-unified-cegar-bufferize=true" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=CEGAR --implicit-check-not=fold-slice-into-scf-for --implicit-check-not=normalize-to-tensor --implicit-check-not=tensor-copy-insertion --implicit-check-not=inline-func-to-scope --implicit-check-not=outline-scope --implicit-check-not=bufferize-module-op
// RUN: bishengir-opt %t/empty.mlir --hivm-v2-pipeline="target=Ascend950PR_9579 enable-unified-cegar-bufferize=true" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=CEGAR --implicit-check-not=fold-slice-into-scf-for --implicit-check-not=normalize-to-tensor --implicit-check-not=tensor-copy-insertion --implicit-check-not=inline-func-to-scope --implicit-check-not=outline-scope --implicit-check-not=bufferize-module-op
// RUN: bishengir-opt %t/empty.mlir --lower-hivm-pipeline="target=Ascend950PR_9579 enable-unified-cegar-bufferize=true" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=CEGAR --implicit-check-not=fold-slice-into-scf-for --implicit-check-not=normalize-to-tensor --implicit-check-not=tensor-copy-insertion --implicit-check-not=inline-func-to-scope --implicit-check-not=outline-scope --implicit-check-not=bufferize-module-op
// RUN: bishengir-opt %t/empty.mlir --hacc-append-device-spec=target=Ascend910B1 --optimize-hivm-pipeline="target=Ascend910B1 enable-unified-cegar-bufferize=true" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=CEGAR --implicit-check-not=fold-slice-into-scf-for --implicit-check-not=normalize-to-tensor --implicit-check-not=tensor-copy-insertion --implicit-check-not=inline-func-to-scope --implicit-check-not=outline-scope --implicit-check-not=bufferize-module-op
// RUN: bishengir-opt %t/full.mlir --hivm-bufferization-pipeline="target=Ascend950PR_9579 enable-unified-cegar-bufferize=true" | FileCheck %s --check-prefix=BUFFERIZED --implicit-check-not=memref.copy --implicit-check-not=tensor.empty --implicit-check-not=tensor.extract_slice --implicit-check-not=tensor.insert_slice --implicit-check-not=bufferization.to_tensor --implicit-check-not=bufferization.materialize_in_destination
// RUN: bishengir-opt %t/full.mlir --hivm-v2-pipeline="target=Ascend950PR_9579 enable-unified-cegar-bufferize=true" --mlir-print-ir-before=hivm-v2-split-kernel 2>&1 | FileCheck %s --check-prefix=FULL --implicit-check-not=tensor.empty --implicit-check-not=bufferization.to_tensor

// RUN: bishengir-opt %t/peak.mlir --hivm-bufferization-pipeline="target=Ascend910B3 enable-unified-cegar-bufferize=true" | FileCheck %s --check-prefix=SMALL
// RUN: bishengir-opt %t/peak.mlir --hivm-bufferization-pipeline="target=Ascend950PR_9579 enable-unified-cegar-bufferize=true" | FileCheck %s --check-prefix=LARGE
// RUN: bishengir-opt %t/modes.mlir --split-input-file --unified-cegar-bufferize="print-stats=true" -o /dev/null 2>&1 | FileCheck %s --check-prefix=MODES
// RUN: bishengir-opt %t/full.mlir --unified-cegar-bufferize="print-stats=true ub-budget-bytes=512" -o /dev/null 2>&1 | FileCheck %s --check-prefix=OVERRIDE
// RUN: bishengir-opt %t/full.mlir --unified-cegar-bufferize="print-stats=true ub-budget-bytes=0" -o /dev/null 2>&1 | FileCheck %s --check-prefix=DISABLED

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

//--- empty.mlir
module {}

//--- full.mlir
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

//--- peak.mlir
// The 208,192-byte peak exceeds the 910B budget and fits on the 950.
// SMALL-LABEL: func.func @peak(
// SMALL: memref.alloc() {{.*}} : memref<2048xf32>
// LARGE-LABEL: func.func @peak(
// LARGE-NOT: memref.alloc() {{.*}} : memref<2048xf32>
// LARGE: return
func.func @peak(%src: tensor<2048xf32>) -> tensor<50000xf32> {
  %dst = tensor.empty() : tensor<50000xf32>
  %tmp = tensor.empty() : tensor<2048xf32>
  %computed = hivm.hir.copy ins(%src : tensor<2048xf32>) outs(%tmp : tensor<2048xf32>) -> tensor<2048xf32>
  %out = tensor.insert_slice %computed into %dst[0] [2048] [1] : tensor<2048xf32> into tensor<50000xf32>
  return %out : tensor<50000xf32>
}

//--- modes.mlir
// MODES: ub-budget=253952
module {}
// -----
// MODES: ub-budget=221184
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @mix() attributes {hivm.vf_mode = #hivm.vf_mode<MIX>} { return }
}
// -----
// MODES: ub-budget=221184
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @simt() attributes {hivm.vf_mode = #hivm.vf_mode<SIMT>} { return }
}
// -----
// MODES: ub-budget=319488
module attributes {hacc.target = #hacc.target<"Ascend960">} {}
// -----
// MODES: ub-budget=262144
module attributes {hacc.target = #hacc.target<"Ascend310B1">} {}
// -----
// MODES: ub-budget=196608
module attributes {hacc.target = #hacc.target<"Ascend910_9362">} {}

// -----
// A partial module spec overrides the target's UB entry and inherits its cache reservation.
// MODES: ub-budget=98304
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">,
  dlti.target_system_spec = #dlti.target_system_spec<"NPU" :
    #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 1048576 : i32>>>} {
  func.func @custom() attributes {hivm.vf_mode = #hivm.vf_mode<MIX>} { return }
}

// OVERRIDE: ub-budget=512
// DISABLED: ub-budget=0
