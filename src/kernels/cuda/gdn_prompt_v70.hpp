// src/kernels/cuda/gdn_prompt_v70.hpp - (Lapilli, V100) the gated delta rule of a prompt chunk on Volta's own tensor cores
// (gdn_prompt_v70.cu), for gdn_prompt.cu.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// The recurrence alone: the output before the closing norm into `y` [T][v_heads][128] and the state after the chunk, of FP32
/// activations h (gdn_prompt.hpp).  `work`: gdn_work_bytes(T).
void gdn_recurrence_v70(float* state, const float* h, const float* gate, const float* beta, float eps, void* work, float* y, int64_t T,
                        void* stream, int v_heads);

}  // namespace basalt::kernels
