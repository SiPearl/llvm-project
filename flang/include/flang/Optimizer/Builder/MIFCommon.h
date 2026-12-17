//===-- MIFCommon.h -------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_OPTIMIZER_TRANSFORMS_MIFCOMMON_H_
#define FORTRAN_OPTIMIZER_TRANSFORMS_MIFCOMMON_H_

#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Dialect/MIF/MIFOps.h"

static constexpr llvm::StringRef coarrayHandleSuffix = "_coarray_handle";
static constexpr llvm::StringRef mifSaveCoarraysAllocName =
    "__mif_save_coarrays_allocate";

namespace mif {

// This function retrieves the uniqName of a coarray by tracing back through the
// FIR/HLFIR operations. If it is a derived type, the component names are
// concatenated as a suffix. This will allow us to directly determine whether we
// need to perform a (de)allocation or an access op or other kind of op in MIF
// using PRIF’s “indirect” procedures (currently not implemented). The
// withComponentNameSuffix parameter lets you specify whether you want to
// include the component names as a suffix (ex: not required for creating
// aliases).
std::string getFullUniqName(mlir::Value addr,
                            bool withComponentNameSuffix = true);

mlir::Value genImageIndex(fir::FirOpBuilder &, mlir::Location loc,
                          mlir::Value coarray, mlir::Value sub,
                          mlir::Value team);

mlir::func::FuncOp getOrCreateInitFunc(fir::FirOpBuilder &builder,
                                       mlir::ModuleOp mod,
                                       llvm::StringRef name);

} // namespace mif

#endif // FORTRAN_OPTIMIZER_TRANSFORMS_MIFCOMMON_H_
