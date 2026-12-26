// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// What the files of this folder share: the table of each level, null where it was not compiled.
#pragma once

#include "ppokit/graph/kernels.hpp"

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define PPOKIT_KERNELS_X86 1
#include <immintrin.h>
#else
#define PPOKIT_KERNELS_X86 0
#endif

#if defined(_MSC_VER)
#define KERNEL_INLINE static __forceinline
#define KERNEL_INLINE_MEMBER static __forceinline
#define KERNEL_INLINE_CONSTEXPR __forceinline constexpr
#define KERNEL_INLINE_LAMBDA
#else
#define KERNEL_INLINE static inline __attribute__((always_inline))
#define KERNEL_INLINE_MEMBER __attribute__((always_inline)) static inline
#define KERNEL_INLINE_CONSTEXPR __attribute__((always_inline)) constexpr
#define KERNEL_INLINE_LAMBDA __attribute__((always_inline))
#endif

namespace ppokit::graph::kernels::detail {

Table const* BaselineTable() noexcept;
Table const* Avx2Table() noexcept;
Table const* Avx512Table() noexcept;

} // namespace ppokit::graph::kernels::detail
