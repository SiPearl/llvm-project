// RUN: fir-opt --mif-convert %s | FileCheck %s

func.func @_QMmPscalar(%arg0: !fir.box<i32> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.box_addr %arg0 : (!fir.box<i32>) -> !fir.ref<i32>
  %2:2 = hlfir.declare %1 dummy_scope %0 arg 1 uniq_name("_QMmFscalarEx") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
  return
}
func.func @_QMmParray(%arg0: !fir.box<!fir.array<10xi32>> {fir.bindc_name = "x", fir.fortran_attrs = #fir.var_attrs<intent_in>}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.box_addr %arg0 : (!fir.box<!fir.array<10xi32>>) -> !fir.ref<!fir.array<10xi32>>
  %c10 = arith.constant 10 : index
  %2 = fir.shape %c10 : (index) -> !fir.shape<1>
  %3:2 = hlfir.declare %1(%2) dummy_scope %0 arg 1 uniq_name("_QMmFarrayEx") fortran_attrs<intent_in> : (!fir.ref<!fir.array<10xi32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xi32>>, !fir.ref<!fir.array<10xi32>>)
  return
}
func.func @_QMmPalloc(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.address_of(@_QMmFallocEx) : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
  %2:2 = hlfir.declare %1 dummy_scope %0 arg 1 uniq_name("_QMmFallocEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>, !fir.dscope) -> (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>, !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>)
  return
}
func.func @_QPpass_array() {
  %0 = fir.alloca !fir.array<0xi64>
  %1 = fir.alloca !fir.array<1xi64>
  %2 = fir.dummy_scope : !fir.dscope
  %3 = fir.address_of(@_QFpass_arrayEa) : !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>
  %4:2 = hlfir.declare %3 uniq_name("_QFpass_arrayEa") : (!fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>) -> (!fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>, !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>)
  %5 = fir.load %4#0 : !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>
  %6 = fir.rebox %5 : (!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>) -> !fir.box<!fir.array<10xi32>>
  %c10_i64 = arith.constant 10 : i64
  %c1_i64 = arith.constant 1 : i64
  %7 = arith.subi %c10_i64, %c1_i64 : i64
  %c1_i64_0 = arith.constant 1 : i64
  %8 = arith.addi %7, %c1_i64_0 : i64
  %9 = fir.convert %8 : (i64) -> index
  %c0 = arith.constant 0 : index
  %10 = arith.cmpi sgt, %9, %c0 : index
  %11 = arith.select %10, %9, %c0 : index
  %12 = fir.shape %11 : (index) -> !fir.shape<1>
  %13 = fir.box_addr %6 : (!fir.box<!fir.array<10xi32>>) -> !fir.ref<!fir.array<10xi32>>
  %14 = fir.embox %13(%12) : (!fir.ref<!fir.array<10xi32>>, !fir.shape<1>) -> !fir.box<!fir.array<10xi32>>
  %c1_i64_1 = arith.constant 1 : i64
  %c0_2 = arith.constant 0 : index
  %15 = fir.coordinate_of %1, %c0_2 : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
  fir.store %c1_i64_1 to %15 : !fir.ref<i64>
  %16 = fir.embox %1 : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
  %17 = fir.embox %0 : (!fir.ref<!fir.array<0xi64>>) -> !fir.box<!fir.array<0xi64>>
  mif.alias_create coarray %14 alias_lcobounds %16 alias_ucobounds %17 alias_uniq_name("_QMmFarrayEx") : (!fir.box<!fir.array<10xi32>>, !fir.box<!fir.array<1xi64>>, !fir.box<!fir.array<0xi64>>) -> ()
  fir.call @_QMmParray(%14) fastmath<contract> : (!fir.box<!fir.array<10xi32>>) -> ()
  %18 = fir.address_of(@_QMmFarrayEx) : !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>
  mif.alias_destroy %18 : (!fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>) -> ()
  return
}
func.func @_QPpass_alloc() {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.alloca !fir.box<!fir.heap<i32>, corank:1> <{bindc_name = "a", uniq_name = "_QFpass_allocEa"}>
  %2 = fir.zero_bits !fir.heap<i32>
  %3 = fir.embox %2 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>, corank:1>
  fir.store %3 to %1 : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
  %4:2 = hlfir.declare %1 uniq_name("_QFpass_allocEa") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>) -> (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>, !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>)
  %5 = fir.convert %4#0 : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %6 = fir.alloca !fir.array<1xi64>
  %7 = fir.alloca !fir.array<0xi64>
  %c0 = arith.constant 0 : index
  %c1_i64 = arith.constant 1 : i64
  %8 = mif.lcobound coarray %4#0 dim %c1_i64 : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>, i64) -> i64
  %9 = fir.coordinate_of %6, %c0 : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
  fir.store %8 to %9 : !fir.ref<i64>
  %10 = fir.embox %6 : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
  %11 = fir.embox %7 : (!fir.ref<!fir.array<0xi64>>) -> !fir.box<!fir.array<0xi64>>
  mif.alias_create coarray %4#0 alias_lcobounds %10 alias_ucobounds %11 alias_uniq_name("_QMmFallocEx") : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>, !fir.box<!fir.array<1xi64>>, !fir.box<!fir.array<0xi64>>) -> ()
  fir.call @_QMmPalloc(%5) fastmath<contract> : (!fir.ref<!fir.box<!fir.heap<i32>>>) -> ()
  %12 = fir.address_of(@_QMmFallocEx) : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
  mif.alias_destroy %12 : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>) -> ()
  %13 = fir.load %4#0 : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
  %14 = fir.box_addr %13 : (!fir.box<!fir.heap<i32>, corank:1>) -> !fir.heap<i32>
  %15 = fir.convert %14 : (!fir.heap<i32>) -> i64
  %c0_i64 = arith.constant 0 : i64
  %16 = arith.cmpi ne, %15, %c0_i64 : i64
  fir.if %16 {
    %17 = fir.absent !fir.box<none>
    %18 = fir.absent !fir.ref<i32>
    mif.dealloc_coarray %4#0 stat %18 errmsg %17 : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>, !fir.ref<i32>, !fir.box<none>) -> ()
  }
  return
}
func.func @_QPpass_element() {
  %0 = fir.alloca !fir.array<0xi64>
  %1 = fir.alloca !fir.array<1xi64>
  %2 = fir.dummy_scope : !fir.dscope
  %3 = fir.address_of(@_QFpass_elementEa) : !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>
  %4:2 = hlfir.declare %3 uniq_name("_QFpass_elementEa") : (!fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>) -> (!fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>, !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>)
  %5 = fir.load %4#0 : !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>
  %c2 = arith.constant 2 : index
  %6 = hlfir.designate %5 (%c2)  : (!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>, index) -> !fir.ref<i32>
  %7 = fir.embox %6 : (!fir.ref<i32>) -> !fir.box<i32>
  %c1_i64 = arith.constant 1 : i64
  %c0 = arith.constant 0 : index
  %8 = fir.coordinate_of %1, %c0 : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
  fir.store %c1_i64 to %8 : !fir.ref<i64>
  %9 = fir.embox %1 : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
  %10 = fir.embox %0 : (!fir.ref<!fir.array<0xi64>>) -> !fir.box<!fir.array<0xi64>>
  mif.alias_create coarray %7 alias_lcobounds %9 alias_ucobounds %10 alias_uniq_name("_QMmFscalarEx") : (!fir.box<i32>, !fir.box<!fir.array<1xi64>>, !fir.box<!fir.array<0xi64>>) -> ()
  fir.call @_QMmPscalar(%7) fastmath<contract> : (!fir.box<i32>) -> ()
  %11 = fir.address_of(@_QMmFscalarEx) : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
  mif.alias_destroy %11 : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>) -> ()
  return
}
func.func @_QPpass_component_element() {
  %0 = fir.alloca !fir.array<0xi64>
  %1 = fir.alloca !fir.array<1xi64>
  %2 = fir.dummy_scope : !fir.dscope
  %3 = fir.address_of(@_QFpass_component_elementEs) : !fir.ref<!fir.box<!fir.heap<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>, corank:1>>
  %4:2 = hlfir.declare %3 uniq_name("_QFpass_component_elementEs") : (!fir.ref<!fir.box<!fir.heap<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>, corank:1>>) -> (!fir.ref<!fir.box<!fir.heap<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>, corank:1>>, !fir.ref<!fir.box<!fir.heap<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>, corank:1>>)
  %5 = fir.load %4#0 : !fir.ref<!fir.box<!fir.heap<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>, corank:1>>
  %6 = fir.box_addr %5 : (!fir.box<!fir.heap<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>, corank:1>) -> !fir.heap<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>
  %c10 = arith.constant 10 : index
  %7 = fir.shape %c10 : (index) -> !fir.shape<1>
  %c3 = arith.constant 3 : index
  %8 = hlfir.designate %6{"v"} <%7> (%c3)  : (!fir.heap<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>, !fir.shape<1>, index) -> !fir.ref<i32>
  %9 = fir.embox %8 : (!fir.ref<i32>) -> !fir.box<i32>
  %c1_i64 = arith.constant 1 : i64
  %c0 = arith.constant 0 : index
  %10 = fir.coordinate_of %1, %c0 : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
  fir.store %c1_i64 to %10 : !fir.ref<i64>
  %11 = fir.embox %1 : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
  %12 = fir.embox %0 : (!fir.ref<!fir.array<0xi64>>) -> !fir.box<!fir.array<0xi64>>
  mif.alias_create coarray %9 alias_lcobounds %11 alias_ucobounds %12 alias_uniq_name("_QMmFscalarEx") : (!fir.box<i32>, !fir.box<!fir.array<1xi64>>, !fir.box<!fir.array<0xi64>>) -> ()
  fir.call @_QMmPscalar(%9) fastmath<contract> : (!fir.box<i32>) -> ()
  %13 = fir.address_of(@_QMmFscalarEx) : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
  mif.alias_destroy %13 : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>) -> ()
  return
}
func.func @_QPpass_element_component() {
  %0 = fir.alloca !fir.array<0xi64>
  %1 = fir.alloca !fir.array<1xi64>
  %2 = fir.dummy_scope : !fir.dscope
  %3 = fir.address_of(@_QFpass_element_componentEs) : !fir.ref<!fir.box<!fir.heap<!fir.array<5x!fir.type<_QMmTt{v:!fir.array<10xi32>}>>>, corank:1>>
  %4:2 = hlfir.declare %3 uniq_name("_QFpass_element_componentEs") : (!fir.ref<!fir.box<!fir.heap<!fir.array<5x!fir.type<_QMmTt{v:!fir.array<10xi32>}>>>, corank:1>>) -> (!fir.ref<!fir.box<!fir.heap<!fir.array<5x!fir.type<_QMmTt{v:!fir.array<10xi32>}>>>, corank:1>>, !fir.ref<!fir.box<!fir.heap<!fir.array<5x!fir.type<_QMmTt{v:!fir.array<10xi32>}>>>, corank:1>>)
  %5 = fir.load %4#0 : !fir.ref<!fir.box<!fir.heap<!fir.array<5x!fir.type<_QMmTt{v:!fir.array<10xi32>}>>>, corank:1>>
  %c2 = arith.constant 2 : index
  %6 = hlfir.designate %5 (%c2)  : (!fir.box<!fir.heap<!fir.array<5x!fir.type<_QMmTt{v:!fir.array<10xi32>}>>>, corank:1>, index) -> !fir.ref<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>
  %c10 = arith.constant 10 : index
  %7 = fir.shape %c10 : (index) -> !fir.shape<1>
  %8 = hlfir.designate %6{"v"}   shape %7 : (!fir.ref<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>, !fir.shape<1>) -> !fir.ref<!fir.array<10xi32>>
  %9 = fir.embox %8(%7) : (!fir.ref<!fir.array<10xi32>>, !fir.shape<1>) -> !fir.box<!fir.array<10xi32>>
  %c10_i64 = arith.constant 10 : i64
  %c1_i64 = arith.constant 1 : i64
  %10 = arith.subi %c10_i64, %c1_i64 : i64
  %c1_i64_0 = arith.constant 1 : i64
  %11 = arith.addi %10, %c1_i64_0 : i64
  %12 = fir.convert %11 : (i64) -> index
  %c0 = arith.constant 0 : index
  %13 = arith.cmpi sgt, %12, %c0 : index
  %14 = arith.select %13, %12, %c0 : index
  %15 = fir.shape %14 : (index) -> !fir.shape<1>
  %16 = fir.box_addr %9 : (!fir.box<!fir.array<10xi32>>) -> !fir.ref<!fir.array<10xi32>>
  %17 = fir.embox %16(%15) : (!fir.ref<!fir.array<10xi32>>, !fir.shape<1>) -> !fir.box<!fir.array<10xi32>>
  %c1_i64_1 = arith.constant 1 : i64
  %c0_2 = arith.constant 0 : index
  %18 = fir.coordinate_of %1, %c0_2 : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
  fir.store %c1_i64_1 to %18 : !fir.ref<i64>
  %19 = fir.embox %1 : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
  %20 = fir.embox %0 : (!fir.ref<!fir.array<0xi64>>) -> !fir.box<!fir.array<0xi64>>
  mif.alias_create coarray %17 alias_lcobounds %19 alias_ucobounds %20 alias_uniq_name("_QMmFarrayEx") : (!fir.box<!fir.array<10xi32>>, !fir.box<!fir.array<1xi64>>, !fir.box<!fir.array<0xi64>>) -> ()
  fir.call @_QMmParray(%17) fastmath<contract> : (!fir.box<!fir.array<10xi32>>) -> ()
  %21 = fir.address_of(@_QMmFarrayEx) : !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>
  mif.alias_destroy %21 : (!fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>) -> ()
  return
}

// CHECK-LABEL: func.func @_QPpass_array()
// CHECK:         %[[ALIAS_CREATE_HANDLE_0:.*]] = fir.address_of(@_QFpass_arrayEa_coarray_handle) : {{.*}}
// CHECK:         fir.call @_QMprifPprif_alias_create({{.*}}) : {{.*}} -> ()
// CHECK:         %[[ALIAS_TARGET_HANDLE_0:.*]] = fir.address_of(@_QMmFarrayEx_coarray_handle) : {{.*}}
// CHECK:         %[[ALIAS_DESTROY_HANDLE_0:.*]] = fir.address_of(@_QMmFarrayEx_coarray_handle) : {{.*}}
// CHECK:         fir.call @_QMprifPprif_alias_destroy(%[[ALIAS_DESTROY_HANDLE_0]]) : {{.*}} -> ()

// CHECK-LABEL: func.func @_QPpass_alloc()
// CHECK:         %[[ALIAS_CREATE_HANDLE_1:.*]] = fir.address_of(@_QFpass_allocEa_coarray_handle) : {{.*}}
// CHECK:         fir.call @_QMprifPprif_alias_create({{.*}}) : {{.*}} -> ()
// CHECK:         %[[ALIAS_TARGET_HANDLE_1:.*]] = fir.address_of(@_QMmFallocEx_coarray_handle) : {{.*}}
// CHECK:         %[[ALIAS_DESTROY_HANDLE_1:.*]] = fir.address_of(@_QMmFallocEx_coarray_handle) : {{.*}}
// CHECK:         fir.call @_QMprifPprif_alias_destroy(%[[ALIAS_DESTROY_HANDLE_1]]) : {{.*}} -> ()

// CHECK-LABEL: func.func @_QPpass_element()
// CHECK:         %[[ALIAS_CREATE_HANDLE_2:.*]] = fir.address_of(@_QFpass_elementEa_coarray_handle) : {{.*}}
// CHECK:         fir.call @_QMprifPprif_alias_create({{.*}}) : {{.*}} -> ()
// CHECK:         %[[ALIAS_TARGET_HANDLE_2:.*]] = fir.address_of(@_QMmFscalarEx_coarray_handle) : {{.*}}
// CHECK:         %[[ALIAS_DESTROY_HANDLE_2:.*]] = fir.address_of(@_QMmFscalarEx_coarray_handle) : {{.*}}
// CHECK:         fir.call @_QMprifPprif_alias_destroy(%[[ALIAS_DESTROY_HANDLE_2]]) : {{.*}} -> ()

// CHECK-LABEL: func.func @_QPpass_component_element()
// CHECK:         %[[ALIAS_CREATE_HANDLE_3:.*]] = fir.address_of(@_QFpass_component_elementEs_coarray_handle) : {{.*}}
// CHECK:         fir.call @_QMprifPprif_alias_create({{.*}}) : {{.*}} -> ()
// CHECK:         %[[ALIAS_TARGET_HANDLE_3:.*]] = fir.address_of(@_QMmFscalarEx_coarray_handle) : {{.*}}
// CHECK:         %[[ALIAS_DESTROY_HANDLE_3:.*]] = fir.address_of(@_QMmFscalarEx_coarray_handle) : {{.*}}
// CHECK:         fir.call @_QMprifPprif_alias_destroy(%[[ALIAS_DESTROY_HANDLE_3]]) : {{.*}} -> ()

// CHECK-LABEL: func.func @_QPpass_element_component()
// CHECK:         %[[ALIAS_CREATE_HANDLE_4:.*]] = fir.address_of(@_QFpass_element_componentEs_coarray_handle) : {{.*}}
// CHECK:         fir.call @_QMprifPprif_alias_create({{.*}}) : {{.*}} -> ()
// CHECK:         %[[ALIAS_TARGET_HANDLE_4:.*]] = fir.address_of(@_QMmFarrayEx_coarray_handle) : {{.*}}
// CHECK:         %[[ALIAS_DESTROY_HANDLE_4:.*]] = fir.address_of(@_QMmFarrayEx_coarray_handle) : {{.*}}
// CHECK:         fir.call @_QMprifPprif_alias_destroy(%[[ALIAS_DESTROY_HANDLE_4]]) : {{.*}} -> ()

// CHECK: fir.global {{.*}} @_QMmFarrayEx_coarray_handle : {{.*}}
// CHECK: fir.global {{.*}} @_QMmFallocEx_coarray_handle : {{.*}}
// CHECK: fir.global {{.*}} @_QMmFscalarEx_coarray_handle : {{.*}}
