// src/models/mistral5/kernels/ops_internal.hpp - helpers shared by ops.cu and ops_ada.cu.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

/// True when the current device is below compute capability 9.0 (the ordinary-load prompt scan).
bool device_below_sm90();

/// The prompt scan on cards below compute capability 9.0: no bulk copies or mbarriers, the same arithmetic.
void gdp_scan_prompt_ada(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state,
                         float* state_out, int rows, int heads, int n, float* out, void* stream);

}  // namespace basalt::models::mistral5
