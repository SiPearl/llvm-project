! RUN: %flang_fc1 -emit-hlfir -fcoarray %s -o - | FileCheck %s

! Test lowering of calls with coarray dummy arguments.

module m
  type t
    integer :: v(10)
  end type
contains
  subroutine scalar(x)
    integer :: x[*]
  end subroutine

! CHECK-LABEL: func.func @_QMmPscalar(
! CHECK-SAME:  %[[ARG0:.*]]: !fir.box<i32> {fir.bindc_name = "x"}) {
! CHECK:       %[[VAL_0:.*]] = fir.dummy_scope : !fir.dscope
! CHECK:       %[[VAL_1:.*]] = fir.box_addr %[[ARG0]] : (!fir.box<i32>) -> !fir.ref<i32>
! CHECK:       %[[VAL_2:.*]]:2 = hlfir.declare %[[VAL_1]] dummy_scope %[[VAL_0]] arg 1 uniq_name("_QMmFscalarEx") : {{.*}}
! CHECK-NOT:   mif.alloc_coarray
! CHECK:       return

  subroutine array(x)
    integer, intent(in) :: x(10)[*]
  end subroutine

! CHECK-LABEL: func.func @_QMmParray(
! CHECK-SAME:  %[[ARG0:.*]]: !fir.box<!fir.array<10xi32>> {fir.bindc_name = "x", fir.fortran_attrs = #fir.var_attrs<intent_in>}) {
! CHECK:       %[[VAL_0:.*]] = fir.dummy_scope : !fir.dscope
! CHECK:       %[[VAL_1:.*]] = fir.box_addr %[[ARG0]] : (!fir.box<!fir.array<10xi32>>) -> !fir.ref<!fir.array<10xi32>>
! CHECK:       %[[C10:.*]] = arith.constant 10 : index
! CHECK:       %[[VAL_2:.*]] = fir.shape %[[C10]] : (index) -> !fir.shape<1>
! CHECK:       %[[VAL_3:.*]]:2 = hlfir.declare %[[VAL_1]](%[[VAL_2]]) dummy_scope %[[VAL_0]] arg 1 uniq_name("_QMmFarrayEx") fortran_attrs<intent_in> : {{.*}}
! CHECK-NOT:   mif.alloc_coarray
! CHECK:       return

  subroutine alloc(x)
    integer, allocatable :: x[:]
  end subroutine

! CHECK-LABEL: func.func @_QMmPalloc(
! CHECK-SAME:  %[[ARG0:.*]]: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "x"}) {
! CHECK:       %[[VAL_0:.*]] = fir.dummy_scope : !fir.dscope
! CHECK:       %[[VAL_1:.*]] = fir.address_of(@_QMmFallocEx) : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
! CHECK:       %[[VAL_2:.*]]:2 = hlfir.declare %[[VAL_1]] dummy_scope %[[VAL_0]] arg 1 uniq_name("_QMmFallocEx") fortran_attrs<allocatable> : {{.*}}
! CHECK-NOT:   mif.alloc_coarray
! CHECK:       return
end module

! Whole array.
subroutine pass_array()
  use m
  integer, save :: a(10)[*]
  call array(a)
end subroutine
! CHECK-LABEL: func.func @_QPpass_array()
! CHECK:    %[[VAL_0:.*]] = fir.alloca !fir.array<0xi64>
! CHECK:    %[[VAL_1:.*]] = fir.alloca !fir.array<1xi64>
! CHECK:    %[[VAL_2:.*]] = fir.dummy_scope : !fir.dscope
! CHECK:    %[[VAL_3:.*]] = fir.address_of(@_QFpass_arrayEa) : !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>
! CHECK:    %[[VAL_4:.*]]:2 = hlfir.declare %[[VAL_3]] uniq_name("_QFpass_arrayEa") : {{.*}}
! CHECK:    %[[VAL_5:.*]] = fir.load %[[VAL_4]]#0 : !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>
! CHECK:    %[[VAL_6:.*]] = fir.rebox %[[VAL_5]] : (!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>) -> !fir.box<!fir.array<10xi32>>
! CHECK:    %[[C10_I64:.*]] = arith.constant 10 : i64
! CHECK:    %[[C1_I64:.*]] = arith.constant 1 : i64
! CHECK:    %[[VAL_7:.*]] = arith.subi %[[C10_I64]], %[[C1_I64]] : i64
! CHECK:    %[[C1_I64_0:.*]] = arith.constant 1 : i64
! CHECK:    %[[VAL_8:.*]] = arith.addi %[[VAL_7]], %[[C1_I64_0]] : i64
! CHECK:    %[[VAL_9:.*]] = fir.convert %[[VAL_8]] : (i64) -> index
! CHECK:    %[[C0:.*]] = arith.constant 0 : index
! CHECK:    %[[VAL_10:.*]] = arith.cmpi sgt, %[[VAL_9]], %[[C0]] : index
! CHECK:    %[[VAL_11:.*]] = arith.select %[[VAL_10]], %[[VAL_9]], %[[C0]] : index
! CHECK:    %[[VAL_12:.*]] = fir.shape %[[VAL_11]] : (index) -> !fir.shape<1>
! CHECK:    %[[VAL_13:.*]] = fir.box_addr %[[VAL_6]] : (!fir.box<!fir.array<10xi32>>) -> !fir.ref<!fir.array<10xi32>>
! CHECK:    %[[VAL_14:.*]] = fir.embox %[[VAL_13]](%[[VAL_12]]) : (!fir.ref<!fir.array<10xi32>>, !fir.shape<1>) -> !fir.box<!fir.array<10xi32>>
! CHECK:    %[[C1_I64_1:.*]] = arith.constant 1 : i64
! CHECK:    %[[C0_2:.*]] = arith.constant 0 : index
! CHECK:    %[[VAL_15:.*]] = fir.coordinate_of %[[VAL_1]], %[[C0_2]] : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
! CHECK:    fir.store %[[C1_I64_1]] to %[[VAL_15]] : !fir.ref<i64>
! CHECK:    %[[VAL_16:.*]] = fir.embox %[[VAL_1]] : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
! CHECK:    %[[VAL_17:.*]] = fir.embox %[[VAL_0]] : (!fir.ref<!fir.array<0xi64>>) -> !fir.box<!fir.array<0xi64>>
! CHECK:    mif.alias_create coarray %[[VAL_14]] alias_lcobounds %[[VAL_16]] alias_ucobounds %[[VAL_17]] alias_uniq_name("_QMmFarrayEx") : {{.*}} -> ()
! CHECK:    fir.call @_QMmParray(%[[VAL_14]]) fastmath<contract> : (!fir.box<!fir.array<10xi32>>) -> ()
! CHECK:    %[[VAL_18:.*]] = fir.address_of(@_QMmFarrayEx) : !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>
! CHECK:    mif.alias_destroy %[[VAL_18]] : (!fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>) -> ()
! CHECK:    return

! Allocatable coarray.
subroutine pass_alloc()
  use m
  integer, allocatable :: a[:]
  call alloc(a)
end subroutine
! CHECK-LABEL: func.func @_QPpass_alloc()
! CHECK:   %[[VAL_0:.*]] = fir.dummy_scope : !fir.dscope
! CHECK:   %[[VAL_1:.*]] = fir.alloca !fir.box<!fir.heap<i32>, corank:1> <{bindc_name = "a", uniq_name = "_QFpass_allocEa"}>
! CHECK:   %[[VAL_2:.*]] = fir.zero_bits !fir.heap<i32>
! CHECK:   %[[VAL_3:.*]] = fir.embox %[[VAL_2]] : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>, corank:1>
! CHECK:   fir.store %[[VAL_3]] to %[[VAL_1]] : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
! CHECK:   %[[VAL_4:.*]]:2 = hlfir.declare %[[VAL_1]] uniq_name("_QFpass_allocEa") fortran_attrs<allocatable> : {{.*}}
! CHECK:   %[[VAL_5:.*]] = fir.convert %[[VAL_4]]#0 : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>) -> !fir.ref<!fir.box<!fir.heap<i32>>>
! CHECK:   %[[VAL_6:.*]] = fir.alloca !fir.array<1xi64>
! CHECK:   %[[VAL_7:.*]] = fir.alloca !fir.array<0xi64>
! CHECK:   %[[C0:.*]] = arith.constant 0 : index
! CHECK:   %[[C1_I64:.*]] = arith.constant 1 : i64
! CHECK:   %[[VAL_8:.*]] = mif.lcobound coarray %[[VAL_4]]#0 dim %[[C1_I64]] : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>, i64) -> i64
! CHECK:   %[[VAL_9:.*]] = fir.coordinate_of %[[VAL_6]], %[[C0]] : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
! CHECK:   fir.store %[[VAL_8]] to %[[VAL_9]] : !fir.ref<i64>
! CHECK:   %[[VAL_10:.*]] = fir.embox %[[VAL_6]] : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
! CHECK:   %[[VAL_11:.*]] = fir.embox %[[VAL_7]] : (!fir.ref<!fir.array<0xi64>>) -> !fir.box<!fir.array<0xi64>>
! CHECK:   mif.alias_create coarray %[[VAL_4]]#0 alias_lcobounds %[[VAL_10]] alias_ucobounds %[[VAL_11]] alias_uniq_name("_QMmFallocEx") : {{.*}} -> ()
! CHECK:   fir.call @_QMmPalloc(%[[VAL_5]]) fastmath<contract> : (!fir.ref<!fir.box<!fir.heap<i32>>>) -> ()
! CHECK:   %[[VAL_12:.*]] = fir.address_of(@_QMmFallocEx) : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
! CHECK:   mif.alias_destroy %[[VAL_12]] : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>) -> ()
! CHECK:   %[[VAL_13:.*]] = fir.load %[[VAL_4]]#0 : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
! CHECK:   %[[VAL_14:.*]] = fir.box_addr %[[VAL_13]] : (!fir.box<!fir.heap<i32>, corank:1>) -> !fir.heap<i32>
! CHECK:   %[[VAL_15:.*]] = fir.convert %[[VAL_14]] : (!fir.heap<i32>) -> i64
! CHECK:   %[[C0_I64:.*]] = arith.constant 0 : i64
! CHECK:   %[[VAL_16:.*]] = arith.cmpi ne, %[[VAL_15]], %[[C0_I64]] : i64
! CHECK:   fir.if %[[VAL_16]] {
! CHECK:     %[[VAL_17:.*]] = fir.absent !fir.box<none>
! CHECK:     %[[VAL_18:.*]] = fir.absent !fir.ref<i32>
! CHECK:     mif.dealloc_coarray %[[VAL_4]]#0 stat %[[VAL_18]] errmsg %[[VAL_17]] : {{.*}} -> ()
! CHECK:   }
! CHECK:   return

! Array element.
subroutine pass_element()
  use m
  integer, save :: a(10)[*]
  call scalar(a(2))
end subroutine
! CHECK-LABEL: func.func @_QPpass_element()
! CHECK:   %[[VAL_0:.*]] = fir.alloca !fir.array<0xi64>
! CHECK:   %[[VAL_1:.*]] = fir.alloca !fir.array<1xi64>
! CHECK:   %[[VAL_2:.*]] = fir.dummy_scope : !fir.dscope
! CHECK:   %[[VAL_3:.*]] = fir.address_of(@_QFpass_elementEa) : !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>
! CHECK:   %[[VAL_4:.*]]:2 = hlfir.declare %[[VAL_3]] uniq_name("_QFpass_elementEa") : {{.*}}
! CHECK:   %[[VAL_5:.*]] = fir.load %[[VAL_4]]#0 : !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>
! CHECK:   %[[C2:.*]] = arith.constant 2 : index
! CHECK:   %[[VAL_6:.*]] = hlfir.designate %[[VAL_5]] (%[[C2]]) : {{.*}}
! CHECK:   %[[VAL_7:.*]] = fir.embox %[[VAL_6]] : (!fir.ref<i32>) -> !fir.box<i32>
! CHECK:   %[[C1_I64:.*]] = arith.constant 1 : i64
! CHECK:   %[[C0:.*]] = arith.constant 0 : index
! CHECK:   %[[VAL_8:.*]] = fir.coordinate_of %[[VAL_1]], %[[C0]] : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
! CHECK:   fir.store %[[C1_I64]] to %[[VAL_8]] : !fir.ref<i64>
! CHECK:   %[[VAL_9:.*]] = fir.embox %[[VAL_1]] : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
! CHECK:   %[[VAL_10:.*]] = fir.embox %[[VAL_0]] : (!fir.ref<!fir.array<0xi64>>) -> !fir.box<!fir.array<0xi64>>
! CHECK:   mif.alias_create coarray %[[VAL_7]] alias_lcobounds %[[VAL_9]] alias_ucobounds %[[VAL_10]] alias_uniq_name("_QMmFscalarEx") : {{.*}} -> ()
! CHECK:   fir.call @_QMmPscalar(%[[VAL_7]]) fastmath<contract> : (!fir.box<i32>) -> ()
! CHECK:   %[[VAL_11:.*]] = fir.address_of(@_QMmFscalarEx) : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
! CHECK:   mif.alias_destroy %[[VAL_11]] : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>) -> ()
! CHECK:   return

! Indexed component.
subroutine pass_component_element()
  use m
  type(t), save :: s[*]
  call scalar(s%v(3))
end subroutine
! CHECK-LABEL: func.func @_QPpass_component_element()
! CHECK:   %[[VAL_0:.*]] = fir.alloca !fir.array<0xi64>
! CHECK:   %[[VAL_1:.*]] = fir.alloca !fir.array<1xi64>
! CHECK:   %[[VAL_2:.*]] = fir.dummy_scope : !fir.dscope
! CHECK:   %[[VAL_3:.*]] = fir.address_of(@_QFpass_component_elementEs) : !fir.ref<!fir.box<!fir.heap<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>, corank:1>>
! CHECK:   %[[VAL_4:.*]]:2 = hlfir.declare %[[VAL_3]] uniq_name("_QFpass_component_elementEs") : {{.*}}
! CHECK:   %[[VAL_5:.*]] = fir.load %[[VAL_4]]#0 : !fir.ref<!fir.box<!fir.heap<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>, corank:1>>
! CHECK:   %[[VAL_6:.*]] = fir.box_addr %[[VAL_5]] : (!fir.box<!fir.heap<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>, corank:1>) -> !fir.heap<!fir.type<_QMmTt{v:!fir.array<10xi32>}>>
! CHECK:   %[[C10:.*]] = arith.constant 10 : index
! CHECK:   %[[VAL_7:.*]] = fir.shape %[[C10]] : (index) -> !fir.shape<1>
! CHECK:   %[[C3:.*]] = arith.constant 3 : index
! CHECK:   %[[VAL_8:.*]] = hlfir.designate %[[VAL_6]]{"v"} <%[[VAL_7]]> (%[[C3]]) : {{.*}}
! CHECK:   %[[VAL_9:.*]] = fir.embox %[[VAL_8]] : (!fir.ref<i32>) -> !fir.box<i32>
! CHECK:   %[[C1_I64:.*]] = arith.constant 1 : i64
! CHECK:   %[[C0:.*]] = arith.constant 0 : index
! CHECK:   %[[VAL_10:.*]] = fir.coordinate_of %[[VAL_1]], %[[C0]] : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
! CHECK:   fir.store %[[C1_I64]] to %[[VAL_10]] : !fir.ref<i64>
! CHECK:   %[[VAL_11:.*]] = fir.embox %[[VAL_1]] : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
! CHECK:   %[[VAL_12:.*]] = fir.embox %[[VAL_0]] : (!fir.ref<!fir.array<0xi64>>) -> !fir.box<!fir.array<0xi64>>
! CHECK:   mif.alias_create coarray %[[VAL_9]] alias_lcobounds %[[VAL_11]] alias_ucobounds %[[VAL_12]] alias_uniq_name("_QMmFscalarEx") : {{.*}} -> ()
! CHECK:   fir.call @_QMmPscalar(%[[VAL_9]]) fastmath<contract> : (!fir.box<i32>) -> ()
! CHECK:   %[[VAL_13:.*]] = fir.address_of(@_QMmFscalarEx) : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
! CHECK:   mif.alias_destroy %[[VAL_13]] : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>) -> ()
! CHECK:   return

! Array component of an array element.
subroutine pass_element_component()
  use m
  type(t), save :: s(5)[*]
  call array(s(2)%v)
end subroutine
! CHECK-LABEL: func.func @_QPpass_element_component()
! CHECK:   %[[VAL_0:.*]] = fir.alloca !fir.array<0xi64>
! CHECK:   %[[VAL_1:.*]] = fir.alloca !fir.array<1xi64>
! CHECK:   %[[VAL_2:.*]] = fir.dummy_scope : !fir.dscope
! CHECK:   %[[VAL_3:.*]] = fir.address_of(@_QFpass_element_componentEs) : !fir.ref<!fir.box<!fir.heap<!fir.array<5x!fir.type<_QMmTt{v:!fir.array<10xi32>}>>>, corank:1>>
! CHECK:   %[[VAL_4:.*]]:2 = hlfir.declare %[[VAL_3]] uniq_name("_QFpass_element_componentEs") : {{.*}}
! CHECK:   %[[VAL_5:.*]] = fir.load %[[VAL_4]]#0 : !fir.ref<!fir.box<!fir.heap<!fir.array<5x!fir.type<_QMmTt{v:!fir.array<10xi32>}>>>, corank:1>>
! CHECK:   %[[C2:.*]] = arith.constant 2 : index
! CHECK:   %[[VAL_6:.*]] = hlfir.designate %[[VAL_5]] (%[[C2]]) : {{.*}}
! CHECK:   %[[C10:.*]] = arith.constant 10 : index
! CHECK:   %[[VAL_7:.*]] = fir.shape %[[C10]] : (index) -> !fir.shape<1>
! CHECK:   %[[VAL_8:.*]] = hlfir.designate %[[VAL_6]]{"v"} shape %[[VAL_7]] : {{.*}}
! CHECK:   %[[VAL_9:.*]] = fir.embox %[[VAL_8]](%[[VAL_7]]) : (!fir.ref<!fir.array<10xi32>>, !fir.shape<1>) -> !fir.box<!fir.array<10xi32>>
! CHECK:   %[[C10_I64:.*]] = arith.constant 10 : i64
! CHECK:   %[[C1_I64:.*]] = arith.constant 1 : i64
! CHECK:   %[[VAL_10:.*]] = arith.subi %[[C10_I64]], %[[C1_I64]] : i64
! CHECK:   %[[C1_I64_0:.*]] = arith.constant 1 : i64
! CHECK:   %[[VAL_11:.*]] = arith.addi %[[VAL_10]], %[[C1_I64_0]] : i64
! CHECK:   %[[VAL_12:.*]] = fir.convert %[[VAL_11]] : (i64) -> index
! CHECK:   %[[C0:.*]] = arith.constant 0 : index
! CHECK:   %[[VAL_13:.*]] = arith.cmpi sgt, %[[VAL_12]], %[[C0]] : index
! CHECK:   %[[VAL_14:.*]] = arith.select %[[VAL_13]], %[[VAL_12]], %[[C0]] : index
! CHECK:   %[[VAL_15:.*]] = fir.shape %[[VAL_14]] : (index) -> !fir.shape<1>
! CHECK:   %[[VAL_16:.*]] = fir.box_addr %[[VAL_9]] : (!fir.box<!fir.array<10xi32>>) -> !fir.ref<!fir.array<10xi32>>
! CHECK:   %[[VAL_17:.*]] = fir.embox %[[VAL_16]](%[[VAL_15]]) : (!fir.ref<!fir.array<10xi32>>, !fir.shape<1>) -> !fir.box<!fir.array<10xi32>>
! CHECK:   %[[C1_I64_1:.*]] = arith.constant 1 : i64
! CHECK:   %[[C0_2:.*]] = arith.constant 0 : index
! CHECK:   %[[VAL_18:.*]] = fir.coordinate_of %[[VAL_1]], %[[C0_2]] : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
! CHECK:   fir.store %[[C1_I64_1]] to %[[VAL_18]] : !fir.ref<i64>
! CHECK:   %[[VAL_19:.*]] = fir.embox %[[VAL_1]] : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
! CHECK:   %[[VAL_20:.*]] = fir.embox %[[VAL_0]] : (!fir.ref<!fir.array<0xi64>>) -> !fir.box<!fir.array<0xi64>>
! CHECK:   mif.alias_create coarray %[[VAL_17]] alias_lcobounds %[[VAL_19]] alias_ucobounds %[[VAL_20]] alias_uniq_name("_QMmFarrayEx") : {{.*}} -> ()
! CHECK:   fir.call @_QMmParray(%[[VAL_17]]) fastmath<contract> : (!fir.box<!fir.array<10xi32>>) -> ()
! CHECK:   %[[VAL_21:.*]] = fir.address_of(@_QMmFarrayEx) : !fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>
! CHECK:   mif.alias_destroy %[[VAL_21]] : (!fir.ref<!fir.box<!fir.heap<!fir.array<10xi32>>, corank:1>>) -> ()
! CHECK:   return
