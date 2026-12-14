#pragma once
// (Lapilli) For a file whose kernels need instructions a V100 has not (cp.async, ldmatrix, the bf16 and int8 tensor cores, the TMA) and
// which no launch on a V100 reaches: its callers take the V100's own kernels.  With `#define asm BASALT_ASM_NEVER_ON_VOLTA` after its
// includes (and `#undef asm` at the end of a header), the file compiles for sm_70 as it is written, and one of its kernels launched
// there all the same stops with a device error instead of giving wrong numbers.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define BASALT_ASM_NEVER_ON_VOLTA __trap(); if constexpr (false) asm
#else
#define BASALT_ASM_NEVER_ON_VOLTA asm
#endif
