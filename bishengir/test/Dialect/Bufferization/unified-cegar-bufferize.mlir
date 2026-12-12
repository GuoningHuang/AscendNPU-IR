// RUN: bishengir-opt -split-input-file -unified-cegar-bufferize %s | FileCheck %s --check-prefixes=CHECK,DEFAULT
// RUN: bishengir-opt -split-input-file -unified-cegar-bufferize="ub-budget-bytes=512" %s | FileCheck %s --check-prefixes=CHECK,TIGHT

// Issue #475: a 60x126 subview of a row-padded 60x128 allocation expands
// to the exact [3840, 128, 1] layout at the VF boundary without inlining.
// CHECK-LABEL: func.func @triton_conv1d_3d_kernel_mix_aiv_outlined_vf_4(
// CHECK-SAME: memref<2x30x126xf32, strided<[3840, 128, 1]
// CHECK: memref.load
// CHECK: memref.store
// CHECK-LABEL: func.func @issue475(
// CHECK-NOT: memref.copy
// CHECK: return
// CHECK-LABEL: func.func @issue475_scalar_vf(
// CHECK-SAME: memref<8xf32, strided<[?], offset: ?>>
// CHECK: memref.load
// CHECK: memref.store
// CHECK-LABEL: func.func @issue475_scalar(
// CHECK: call @issue475_scalar_vf
// CHECK-NOT: memref.copy
// CHECK: return
module {
  func.func @triton_conv1d_3d_kernel_mix_aiv_outlined_vf_4(%v: tensor<2x30x126xf32>) -> tensor<2x30x126xf32> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %one = arith.constant 1.0 : f32
    %r = scf.for %i = %c0 to %c2 step %c1 iter_args(%t = %v) -> (tensor<2x30x126xf32>) {
      %old = tensor.extract %t[%i, %c0, %c0] : tensor<2x30x126xf32>
      %new = arith.addf %old, %one : f32
      %next = tensor.insert %new into %t[%i, %c0, %c0] : tensor<2x30x126xf32>
      scf.yield %next : tensor<2x30x126xf32>
    }
    return %r : tensor<2x30x126xf32>
  }
  func.func @issue475() -> tensor<60x128xf32> {
    %e = tensor.empty() : tensor<60x128xf32>
    %slice = tensor.extract_slice %e[0, 0] [60, 126] [1, 1] : tensor<60x128xf32> to tensor<60x126xf32>
    %expanded = tensor.expand_shape %slice [[0, 1], [2]] output_shape [2, 30, 126] : tensor<60x126xf32> into tensor<2x30x126xf32>
    %v = func.call @triton_conv1d_3d_kernel_mix_aiv_outlined_vf_4(%expanded) {hivm.vector_function} : (tensor<2x30x126xf32>) -> tensor<2x30x126xf32>
    %collapsed = tensor.collapse_shape %v [[0, 1], [2]] : tensor<2x30x126xf32> into tensor<60x126xf32>
    %out = tensor.insert_slice %collapsed into %e[0, 0] [60, 126] [1, 1] : tensor<60x126xf32> into tensor<60x128xf32>
    return %out : tensor<60x128xf32>
  }
  func.func @issue475_scalar_vf(%arg0: tensor<8xf32>) -> tensor<8xf32> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %one = arith.constant 1.0 : f32
    %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%t = %arg0) -> (tensor<8xf32>) {
      %old = tensor.extract %t[%i] : tensor<8xf32>
      %new = arith.addf %old, %one : f32
      %next = tensor.insert %new into %t[%i] : tensor<8xf32>
      scf.yield %next : tensor<8xf32>
    }
    return %r : tensor<8xf32>
  }
  func.func @issue475_scalar(%off: index, %stride: index) -> tensor<64xf32> {
    %e = tensor.empty() : tensor<64xf32>
    %slice = tensor.extract_slice %e[%off] [8] [%stride] : tensor<64xf32> to tensor<8xf32>
    %v = func.call @issue475_scalar_vf(%slice) {hivm.vector_function} : (tensor<8xf32>) -> tensor<8xf32>
    %out = tensor.insert_slice %v into %e[%off] [8] [%stride] : tensor<8xf32> into tensor<64xf32>
    return %out : tensor<64xf32>
  }
}

// -----

// #475: incompatible offsets require a specialized clone. A multi-block VF
// remains a normal function; neither caller inlines into a scope.
// CHECK-LABEL: func.func @vf_multiblock(
// CHECK-SAME: memref<8xf32, strided<[?], offset: ?>>
// CHECK: cf.cond_br
// CHECK-LABEL: func.func @two_layout_sites(
// CHECK: call @vf_multiblock{{(_layout_[0-9]+)?}}
// CHECK: call @vf_multiblock{{(_layout_[0-9]+)?}}
// CHECK-LABEL: func.func @vf_multiblock_layout_
// CHECK-SAME: memref<8xf32, strided<[?]>>
module {
  func.func @vf_multiblock(%a: tensor<8xf32>, %test: i1) -> tensor<8xf32> attributes {hivm.vector_function} {
    cf.cond_br %test, ^yes, ^no
  ^yes:
    return %a : tensor<8xf32>
  ^no:
    return %a : tensor<8xf32>
  }
  func.func @two_layout_sites(%off: index, %stride: index, %cond: i1) -> (tensor<64xf32>, tensor<64xf32>) {
    %a = tensor.empty() : tensor<64xf32>
    %b = tensor.empty() : tensor<64xf32>
    %dynamic = tensor.extract_slice %a[%off] [8] [%stride] : tensor<64xf32> to tensor<8xf32>
    %zero = tensor.extract_slice %b[0] [8] [%stride] : tensor<64xf32> to tensor<8xf32>
    %ra = func.call @vf_multiblock(%dynamic, %cond) : (tensor<8xf32>, i1) -> tensor<8xf32>
    %rb = func.call @vf_multiblock(%zero, %cond) : (tensor<8xf32>, i1) -> tensor<8xf32>
    %oa = tensor.insert_slice %ra into %a[%off] [8] [%stride] : tensor<8xf32> into tensor<64xf32>
    %ob = tensor.insert_slice %rb into %b[0] [8] [%stride] : tensor<8xf32> into tensor<64xf32>
    return %oa, %ob : tensor<64xf32>, tensor<64xf32>
  }
}

// -----

// Compatible call-site layouts join without a clone.
// CHECK-LABEL: func.func @vf_shared(
// CHECK-NOT: func.func @vf_shared_layout_
// CHECK-LABEL: func.func @compatible_sites(
// CHECK: call @vf_shared(
// CHECK: call @vf_shared(
module {
  func.func @vf_shared(%a: tensor<8xf32>) -> tensor<8xf32> {
    return %a : tensor<8xf32>
  }
  func.func @compatible_sites(%stride: index) -> (tensor<64xf32>, tensor<64xf32>) {
    %a = tensor.empty() : tensor<64xf32>
    %b = tensor.empty() : tensor<64xf32>
    %s0 = tensor.extract_slice %a[0] [8] [%stride] : tensor<64xf32> to tensor<8xf32>
    %s1 = tensor.extract_slice %b[0] [8] [%stride] : tensor<64xf32> to tensor<8xf32>
    %r0 = func.call @vf_shared(%s0) : (tensor<8xf32>) -> tensor<8xf32>
    %r1 = func.call @vf_shared(%s1) : (tensor<8xf32>) -> tensor<8xf32>
    %o0 = tensor.insert_slice %r0 into %a[0] [8] [%stride] : tensor<8xf32> into tensor<64xf32>
    %o1 = tensor.insert_slice %r1 into %b[0] [8] [%stride] : tensor<8xf32> into tensor<64xf32>
    return %o0, %o1 : tensor<64xf32>, tensor<64xf32>
  }
}

// -----

// #518 row-wise subviews are independent over loop iterations.
// CHECK-LABEL: func.func @rowwise_reuse(
// CHECK-NOT: memref.copy
// CHECK: scf.for
// CHECK: memref.copy
// CHECK: scf.yield
// CHECK-NOT: memref.copy
// CHECK: return
func.func @rowwise_reuse(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c1 = arith.constant 1 : index
  %out = scf.for %i = %c0 to %c8 step %c1 iter_args(%dst = %b) -> (tensor<8x8xf32>) {
    %row = tensor.extract_slice %a[%i, 0] [1, 8] [1, 1] : tensor<8x8xf32> to tensor<1x8xf32>
    %updated = tensor.insert_slice %row into %dst[%i, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<8x8xf32>
    scf.yield %updated : tensor<8x8xf32>
  }
  return %out : tensor<8x8xf32>
}

// -----

// #518 transpose reads a different row than the one it overwrites: RaW.
// CHECK-LABEL: func.func @transpose_conflict(
// CHECK: %[[TRANSPOSE_COPY:.*]] = memref.alloc() {{.*}} : memref<8x8xf32>
// CHECK: memref.copy %{{.*}}, %[[TRANSPOSE_COPY]] : memref<8x8xf32> to memref<8x8xf32>
func.func @transpose_conflict(%a: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c1 = arith.constant 1 : index
  %c7 = arith.constant 7 : index
  %result = scf.for %i = %c0 to %c8 step %c1 iter_args(%dst = %a) -> (tensor<8x8xf32>) {
    %j = arith.subi %c7, %i : index
    %row = tensor.extract_slice %dst[%j, 0] [1, 8] [1, 1] : tensor<8x8xf32> to tensor<1x8xf32>
    %next = tensor.insert_slice %row into %dst[%i, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<8x8xf32>
    scf.yield %next : tensor<8x8xf32>
  }
  return %result : tensor<8x8xf32>
}

// -----

// #518 nested slice loops need no FoldSliceIntoScfFor pipeline pass.
// CHECK-LABEL: func.func @nested_slice_loop(
// CHECK-NOT: memref.copy
// CHECK: return
func.func @nested_slice_loop(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %i = %c0 to %c4 step %c1 iter_args(%dst = %a) -> (tensor<4x8xf32>) {
    %row = tensor.extract_slice %dst[%i, 0] [1, 8] [1, 1] : tensor<4x8xf32> to tensor<1x8xf32>
    %updated = scf.for %j = %c0 to %c1 step %c1 iter_args(%part = %row) -> (tensor<1x8xf32>) {
      scf.yield %part : tensor<1x8xf32>
    }
    %out = tensor.insert_slice %updated into %dst[%i, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<4x8xf32>
    scf.yield %out : tensor<4x8xf32>
  }
  return %result : tensor<4x8xf32>
}

// -----

// #549: a select is guarded forwarding, and a read-only store never writes
// either arm. No speculative copies on the select operands.
// CHECK-LABEL: func.func @select_store(
// CHECK-NOT: memref.copy
// CHECK: hivm.hir.store
func.func @select_store(%cond: i1, %a: tensor<32xf32>, %b: tensor<32xf32>, %out: memref<32xf32>) {
  %chosen = arith.select %cond, %a, %b : tensor<32xf32>
  hivm.hir.store ins(%chosen : tensor<32xf32>) outs(%out : memref<32xf32>)
  return
}

// -----

// #549 select in a loop: branches remain independent before a writable use.
// CHECK-LABEL: func.func @select_loop(
// CHECK: scf.for
func.func @select_loop(%cond: i1, %a: tensor<32xf32>, %b: tensor<32xf32>) -> tensor<32xf32> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %i = %c0 to %c4 step %c1 iter_args(%old = %a) -> (tensor<32xf32>) {
    %chosen = arith.select %cond, %old, %b : tensor<32xf32>
    %value = tensor.extract %chosen[%i] : tensor<32xf32>
    %next = tensor.insert %value into %old[%i] : tensor<32xf32>
    scf.yield %next : tensor<32xf32>
  }
  return %result : tensor<32xf32>
}

// -----

// PlanMemory FlipIf: one copy after the old-tensor debug in the then branch.
// CHECK-LABEL: func.func @plan_memory_flip_if(
// CHECK: scf.if
// CHECK: hivm.hir.debug
// CHECK: memref.copy
// CHECK: scf.yield
// CHECK: } else {
// CHECK-NOT: memref.copy
// CHECK: scf.yield
func.func @plan_memory_flip_if(%condition: i1, %input: tensor<256xf16>, %rhs: tensor<256xf16>) -> tensor<256xf16> {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%old = %input) -> (tensor<256xf16>) {
    %next = scf.if %condition -> tensor<256xf16> {
      %e = tensor.empty() : tensor<256xf16>
      %new = hivm.hir.vadd ins(%old, %rhs : tensor<256xf16>, tensor<256xf16>) outs(%e : tensor<256xf16>) -> tensor<256xf16>
      hivm.hir.debug {debugtype = "print", hex = false, prefix = "old", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %old : tensor<256xf16>
      scf.yield %new : tensor<256xf16>
    } else {
      scf.yield %old : tensor<256xf16>
    }
    scf.yield %next : tensor<256xf16>
  }
  return %result : tensor<256xf16>
}

// -----

// Empty elimination: short-circuit a local slice in the 248 KiB budget.
// DEFAULT-LABEL: func.func @short_circuit(
// DEFAULT-NOT: memref.copy
// DEFAULT: return
// TIGHT-LABEL: func.func @short_circuit(
// TIGHT: memref.alloc() {{.*}} : memref<128xf32>
func.func @short_circuit(%src: tensor<128xf32>) -> tensor<4096xf32> {
  %dst = tensor.empty() : tensor<4096xf32>
  %tmp = tensor.empty() : tensor<128xf32>
  %computed = hivm.hir.copy ins(%src : tensor<128xf32>) outs(%tmp : tensor<128xf32>) -> tensor<128xf32>
  %out = tensor.insert_slice %computed into %dst[0] [128] [1] : tensor<128xf32> into tensor<4096xf32>
  return %out : tensor<4096xf32>
}

// -----

// Internal to_tensor bridge must trace a memref select through scf.for and
// identify the earlier store without normalize-to-tensor.
// CHECK-LABEL: func.func @to_tensor_scf_select(
// CHECK: memref.store
// CHECK: return
func.func @to_tensor_scf_select(%condition: i1, %a: memref<16xf32>, %b: memref<16xf32>, %x: f32) -> tensor<16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %chosen = arith.select %condition, %a, %b : memref<16xf32>
  %result = scf.for %i = %c0 to %c1 step %c1 iter_args(%ref = %chosen) -> (memref<16xf32>) {
    memref.store %x, %ref[%i] : memref<16xf32>
    scf.yield %ref : memref<16xf32>
  }
  %tensor = bufferization.to_tensor %result restrict writable : memref<16xf32>
  return %tensor : tensor<16xf32>
}

// -----

// Memory-space isolation runs inside the unified pass.
// CHECK-LABEL: func.func @to_tensor_memory_space(
// CHECK: memref.memory_space_cast
func.func @to_tensor_memory_space() -> tensor<256xf16> {
  %alloc = memref.alloc() : memref<256xf16, #hivm.address_space<ub>>
  %tensor = bufferization.to_tensor %alloc restrict writable : memref<256xf16, #hivm.address_space<ub>>
  return %tensor : tensor<256xf16>
}

// -----

// A preload scope keeps the yield copy within its region before scope.return.
// CHECK-LABEL: func.func @preload_yield_copy(
// CHECK: scope.scope
// CHECK: hivm.hir.debug
// CHECK: memref.copy
// CHECK: scope.return
// CHECK: scf.yield
func.func @preload_yield_copy(%init: tensor<256xf16>, %rhs: tensor<256xf16>) -> tensor<256xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%old = %init) -> (tensor<256xf16>) {
    %next = scope.scope : () -> tensor<256xf16> {
      %e = tensor.empty() : tensor<256xf16>
      %new = hivm.hir.vadd ins(%old, %rhs : tensor<256xf16>, tensor<256xf16>) outs(%e : tensor<256xf16>) -> tensor<256xf16>
      hivm.hir.debug {debugtype = "print", hex = false, prefix = "old", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %old : tensor<256xf16>
      scope.return %new : tensor<256xf16>
    } {hivm.preload_num = 1 : i32}
    scf.yield %next : tensor<256xf16>
  }
  return %result : tensor<256xf16>
}

// -----

// Issue #518: row-wise test_vf inside the outer scf.for.
// CHECK-LABEL: func.func @test_vf(
// CHECK-NOT: memref.copy
// CHECK-LABEL: func.func @test_not_conflict_in_vf(
// CHECK-NOT: memref.copy
// CHECK: scf.yield
module {
  func.func @init_vf(%arg0: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %0 = vector.constant_mask [16] : vector<64xi1>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg0) -> (tensor<16x16xf32>) {
      %extracted_slice_0 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %3 = vector.transfer_write %cst, %extracted_slice_0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %1 : tensor<16x16xf32>
  }
  func.func @test_vf(%arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg1) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %extracted_slice_0 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %2 = vector.transfer_read %extracted_slice[%c0], %cst_1, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
      %3 = vector.transfer_write %2, %extracted_slice_0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %1 : tensor<16x16xf32>
  }
  func.func @test_not_conflict_in_vf(%arg0: tensor<16x16xf32>, %arg1: memref<16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16x16xf32>
    %1 = func.call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16x16xf32>) -> tensor<16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16xf32>) : i32 {
      %3 = tensor.empty() : tensor<16x16xf32>
      %4 = func.call @test_vf(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %4 : tensor<16x16xf32>
    }
    return
  }
}

// -----

// Issue #518: transposed VF reads overlap later row writes.
// CHECK-LABEL: func.func @test_transpose_in_vf(
// CHECK: memref.copy
// CHECK: scf.yield
module {
  func.func @init_vf(%arg0: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %0 = vector.constant_mask [16] : vector<64xi1>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg0) -> (tensor<16x16xf32>) {
      %extracted_slice_0 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %3 = vector.transfer_write %cst, %extracted_slice_0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %1 : tensor<16x16xf32>
  }

  func.func @test_vf(%arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg1) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%c0, %arg2] [16, 1] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %extracted_slice_0 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %2 = vector.transfer_read %extracted_slice[%c0], %cst_1, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
      %3 = vector.transfer_write %2, %extracted_slice_0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %1 : tensor<16x16xf32>
  }
  func.func @test_transpose_in_vf(%arg0: tensor<16x16xf32>, %arg1: memref<16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16x16xf32>
    %1 = func.call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16x16xf32>) -> tensor<16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16xf32>) : i32 {
      %3 = tensor.empty() : tensor<16x16xf32>
      %4 = func.call @test_vf(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %4 : tensor<16x16xf32>
    }
    return
  }
}

// -----

// Issue #518: 3D nested VF needs no fold-slice-into-scf-for pass.
// CHECK-LABEL: func.func @fold_slice_into_for(
// CHECK-NOT: memref.copy
// CHECK-LABEL: func.func @test_not_conflict_in_vf_with_nest_loop(
// CHECK-NOT: memref.copy
// CHECK: scf.yield
module {
  func.func @fold_slice_into_for(%arg0: tensor<16x16x16xf32>, %arg1: tensor<16x16x16xf32>) -> tensor<16x16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg1) -> (tensor<16x16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg3[%arg2, %c0, %c0] [1, 16, 16] [1, 1, 1] : tensor<16x16x16xf32> to tensor<16x16xf32>
      %2 = scf.for %arg4 = %c0 to %c16 step %c1 iter_args(%arg5 = %extracted_slice) -> (tensor<16x16xf32>) {
        %extracted_slice_0 = tensor.extract_slice %arg0[%arg2, %arg4, 0] [1, 1, 16] [1, 1, 1] : tensor<16x16x16xf32> to tensor<16xf32>
        %extracted_slice_1 = tensor.extract_slice %arg5[%arg4, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
        %3 = vector.transfer_read %extracted_slice_0[%c0], %cst, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
        %4 = vector.transfer_write %3, %extracted_slice_1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
        %inserted_slice_2 = tensor.insert_slice %4 into %arg5[%arg4, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
        scf.yield %inserted_slice_2 : tensor<16x16xf32>
      }
      %inserted_slice = tensor.insert_slice %2 into %arg3[%arg2, %c0, %c0] [1, 16, 16] [1, 1, 1] : tensor<16x16xf32> into tensor<16x16x16xf32>
      scf.yield %inserted_slice : tensor<16x16x16xf32>
    }
    return %1 : tensor<16x16x16xf32>
  }
  func.func @test_not_conflict_in_vf_with_nest_loop(%arg0: tensor<16x16x16xf32>, %arg1: memref<16x16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<16x16x16xf32>
    %1 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%0 : tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16x16xf32>)  : i32 {
      %3 = tensor.empty() : tensor<16x16x16xf32>
      %4 = func.call @fold_slice_into_for(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16x16x16xf32>, tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
      scf.yield %4 : tensor<16x16x16xf32>
    }
    return
  }
}

// -----

// Mixed memref inputs and a tensor destination are legal in the source IR.
// Erase a dead tensor computation, and normalize the live one for bufferization.
// CHECK-LABEL: func.func @select_read_only_mixed_arm(
// CHECK-NOT: hivm.hir.vadd
// CHECK-NOT: memref.copy
// CHECK: return
// CHECK-LABEL: func.func @live_mixed_memref_input_vadd(
// CHECK-NOT: memref.copy
// CHECK-NOT: tensor.
// CHECK: hivm.hir.vadd ins(%[[SEL:.*]], %[[SEL]] : memref<2x4x16x16xf32, #hivm.address_space<ub>>, memref<2x4x16x16xf32, #hivm.address_space<ub>>)
// CHECK-NOT: memref.copy
// CHECK-NOT: tensor.
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @select_read_only_mixed_arm(%addr: i64, %cond: i1) -> tensor<2x4x16x16xf32> {
    %ping = memref.alloc() : memref<2x4x16x16xf32, #hivm.address_space<ub>>
    %other = hivm.hir.pointer_cast(%addr) : memref<2x4x16x16xf32, #hivm.address_space<ub>>
    %sel = arith.select %cond, %ping, %other : memref<2x4x16x16xf32, #hivm.address_space<ub>>
    %e = tensor.empty() : tensor<2x4x16x16xf32>
    %r = hivm.hir.vadd ins(%sel, %sel : memref<2x4x16x16xf32, #hivm.address_space<ub>>, memref<2x4x16x16xf32, #hivm.address_space<ub>>) outs(%e : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
    %cast = memref.memory_space_cast %ping : memref<2x4x16x16xf32, #hivm.address_space<ub>> to memref<2x4x16x16xf32>
    %t = bufferization.to_tensor %cast restrict writable : memref<2x4x16x16xf32>
    return %t : tensor<2x4x16x16xf32>
  }
  func.func @live_mixed_memref_input_vadd(%ping: memref<2x4x16x16xf32, #hivm.address_space<ub>>, %other: memref<2x4x16x16xf32, #hivm.address_space<ub>>, %cond: i1) -> tensor<2x4x16x16xf32> {
    %sel = arith.select %cond, %ping, %other : memref<2x4x16x16xf32, #hivm.address_space<ub>>
    %e = tensor.empty() : tensor<2x4x16x16xf32>
    %r = hivm.hir.vadd ins(%sel, %sel : memref<2x4x16x16xf32, #hivm.address_space<ub>>, memref<2x4x16x16xf32, #hivm.address_space<ub>>) outs(%e : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
    return %r : tensor<2x4x16x16xf32>
  }
}

// -----

// Block 17: returning both SSA versions must preserve the old contents.
// CHECK-LABEL: func.func @return_old_and_updated(
// CHECK-SAME: %[[ORIGINAL:.*]]: memref<4xf32>, %[[VAL:.*]]: f32) -> memref<4xf32>
// CHECK: %[[COPY:.*]] = memref.alloc() {{.*}} : memref<4xf32>
// CHECK: memref.copy %[[ORIGINAL]], %[[COPY]] : memref<4xf32> to memref<4xf32>
// CHECK: memref.store %[[VAL]], %[[COPY]]
// CHECK: return %[[COPY]] : memref<4xf32>
func.func @return_old_and_updated(%t: tensor<4xf32>, %value: f32) -> (tensor<4xf32>, tensor<4xf32>) {
  %c0 = arith.constant 0 : index
  %updated = tensor.insert %value into %t[%c0] : tensor<4xf32>
  return %t, %updated : tensor<4xf32>, tensor<4xf32>
}

// -----

// Block 18: a non-writable bridge is copied only when a write uses it.
// CHECK-LABEL: func.func @write_readonly_to_tensor(
// CHECK-SAME: %[[READONLY:.*]]: memref<4xf32>
// CHECK: %[[COPY:.*]] = memref.alloc() {{.*}} : memref<4xf32>
// CHECK: memref.copy %[[READONLY]], %[[COPY]] : memref<4xf32> to memref<4xf32>
// CHECK: memref.store %{{.*}}, %[[COPY]]
// CHECK: return
func.func @write_readonly_to_tensor(%m: memref<4xf32>, %value: f32) -> tensor<4xf32> {
  %c0 = arith.constant 0 : index
  %t = bufferization.to_tensor %m restrict : memref<4xf32>
  %updated = tensor.insert %value into %t[%c0] : tensor<4xf32>
  return %updated : tensor<4xf32>
}

// CHECK-LABEL: func.func @read_readonly_to_tensor(
// CHECK-NOT: memref.copy
// CHECK: memref.load
// CHECK-NOT: memref.copy
// CHECK: return
func.func @read_readonly_to_tensor(%m: memref<4xf32>) -> f32 {
  %c0 = arith.constant 0 : index
  %t = bufferization.to_tensor %m restrict : memref<4xf32>
  %value = tensor.extract %t[%c0] : tensor<4xf32>
  return %value : f32
}

// A result-less call must also isolate its mutated read-only actual argument.
// CHECK-LABEL: func.func @call_mutating_readonly_tensor(
// CHECK: memref.copy
// CHECK: call @consume_written
func.func @call_mutating_readonly_tensor(%m: memref<4xf32>, %out: memref<4xf32>, %value: f32) {
  %t = bufferization.to_tensor %m restrict : memref<4xf32>
  func.call @consume_written(%t, %out, %value) : (tensor<4xf32>, memref<4xf32>, f32) -> ()
  return
}

func.func @consume_written(%arg: tensor<4xf32>, %out: memref<4xf32>, %value: f32) {
  %c0 = arith.constant 0 : index
  %updated = tensor.insert %value into %arg[%c0] : tensor<4xf32>
  hivm.hir.store ins(%updated : tensor<4xf32>) outs(%out : memref<4xf32>)
  return
}

// -----

// Block 19: an index defined after empty cannot be used by a hoisted slice.
// CHECK-LABEL: func.func @short_circuit_late_dynamic_offset(
// CHECK: arith.addi
// CHECK: memref.subview
// CHECK: return
func.func @short_circuit_late_dynamic_offset(%src: tensor<4xf32>, %base: index) -> tensor<16xf32> {
  %dest = tensor.empty() : tensor<16xf32>
  %tmp = tensor.empty() : tensor<4xf32>
  %c0 = arith.constant 0 : index
  %offset = arith.addi %base, %c0 : index
  %computed = hivm.hir.copy ins(%src : tensor<4xf32>) outs(%tmp : tensor<4xf32>) -> tensor<4xf32>
  %out = tensor.insert_slice %computed into %dest[%offset] [4] [1] : tensor<4xf32> into tensor<16xf32>
  return %out : tensor<16xf32>
}

// -----

// Block 20: the producer and an intervening operation read the old dest.
// DEFAULT-LABEL: func.func @short_circuit_stencil_reads_dest(
// DEFAULT: linalg.generic
// DEFAULT: memref.copy
// DEFAULT-LABEL: func.func @short_circuit_intervening_read_dest(
// DEFAULT: memref.load
// DEFAULT: memref.copy
func.func @short_circuit_stencil_reads_dest() -> tensor<16xf32> {
  %dest = tensor.empty() : tensor<16xf32>
  %tmp = tensor.empty() : tensor<4xf32>
  %read = tensor.extract_slice %dest[0] [4] [1] : tensor<16xf32> to tensor<4xf32>
  %computed = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      ins(%read : tensor<4xf32>) outs(%tmp : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4xf32>
  %out = tensor.insert_slice %computed into %dest[0] [4] [1] : tensor<4xf32> into tensor<16xf32>
  return %out : tensor<16xf32>
}

func.func @short_circuit_intervening_read_dest(%src: tensor<4xf32>) -> (tensor<16xf32>, f32) {
  %dest = tensor.empty() : tensor<16xf32>
  %tmp = tensor.empty() : tensor<4xf32>
  %c0 = arith.constant 0 : index
  %old = tensor.extract %dest[%c0] : tensor<16xf32>
  %computed = hivm.hir.copy ins(%src : tensor<4xf32>) outs(%tmp : tensor<4xf32>) -> tensor<4xf32>
  %out = tensor.insert_slice %computed into %dest[0] [4] [1] : tensor<4xf32> into tensor<16xf32>
  return %out, %old : tensor<16xf32>, f32
}

// -----

// Block 21: dead tensor results do not license dropping captured stores.
// CHECK-LABEL: func.func @keep_effectful_dead_generic(
// CHECK: memref.store
// CHECK: return
func.func @keep_effectful_dead_generic(%arg: tensor<4xf32>, %side: memref<4xf32>) {
  %tmp = tensor.empty() : tensor<4xf32>
  %c0 = arith.constant 0 : index
  %dead = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      ins(%arg : tensor<4xf32>) outs(%tmp : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    memref.store %in, %side[%c0] : memref<4xf32>
    linalg.yield %in : f32
  } -> tensor<4xf32>
  return
}

// -----

// Block 22: the next CFG iteration reads the block argument before writing.
// CHECK-LABEL: func.func @cfg_backedge_loop_conflict(
// CHECK: memref.copy
// CHECK: cf.cond_br
func.func @cfg_backedge_loop_conflict(%init: tensor<4xf32>, %value: f32, %again: i1) -> (tensor<4xf32>, f32) {
  %c0 = arith.constant 0 : index
  cf.br ^loop(%init : tensor<4xf32>)
^loop(%current: tensor<4xf32>):
  %old = tensor.extract %current[%c0] : tensor<4xf32>
  %next = tensor.insert %value into %current[%c0] : tensor<4xf32>
  cf.cond_br %again, ^loop(%next : tensor<4xf32>), ^exit(%next, %old : tensor<4xf32>, f32)
^exit(%result: tensor<4xf32>, %oldValue: f32):
  return %result, %oldValue : tensor<4xf32>, f32
}

// -----

// Block 23: preserve both dynamic and static external layout contracts.
// CHECK: #[[$DYN_MAP:[a-zA-Z0-9_]+]] = affine_map<(d0)[s0] -> (d0 * s0)>
// CHECK: #[[$STATIC_MAP:[a-zA-Z0-9_]+]] = affine_map<(d0) -> (d0 * 2)>
// CHECK-LABEL: func.func private @ext_dyn_strided(
// CHECK-SAME: memref<4xf32, #[[$DYN_MAP]]> {bufferization.buffer_layout = #[[$DYN_MAP]]}
// CHECK-LABEL: func.func @call_ext_dyn_strided(
// CHECK: memref.cast
// CHECK: call @ext_dyn_strided
// CHECK-LABEL: func.func private @ext_strided(
// CHECK-SAME: memref<4xf32, #[[$STATIC_MAP]]> {bufferization.buffer_layout = #[[$STATIC_MAP]]}
// CHECK-LABEL: func.func @call_ext_strided(
// CHECK: memref.subview
// CHECK: call @ext_strided
func.func private @ext_dyn_strided(%arg: tensor<4xf32> {bufferization.buffer_layout = affine_map<(d0)[s0] -> (d0 * s0)>})
func.func @call_ext_dyn_strided(%arg: tensor<4xf32>) {
  func.call @ext_dyn_strided(%arg) : (tensor<4xf32>) -> ()
  return
}

func.func private @ext_strided(%arg: tensor<4xf32> {bufferization.buffer_layout = affine_map<(d0) -> (d0 * 2)>})
func.func @call_ext_strided(%buf: tensor<8xf32>) {
  %slice = tensor.extract_slice %buf[0] [4] [2] : tensor<8xf32> to tensor<4xf32>
  func.call @ext_strided(%slice) : (tensor<4xf32>) -> ()
  return
}
