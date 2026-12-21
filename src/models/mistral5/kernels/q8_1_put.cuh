// src/models/mistral5/kernels/q8_1_put.cuh - a q8_1 code written from a warp of 32 consecutive values, the bits of
// basalt::kernels::native_quantize_q8_1: the glue kernels that feed a product leave its codes beside their output.
#pragma once

#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::models::mistral5 {

struct Q81 {   // a q8_1 block, as native_quantize_q8_1 writes it
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "q8_1 block");

/// Value i of a q8_1 row set from the warp's lanes, lane l holding value i - i % 32 + l (every lane calls it).
__device__ __forceinline__ void q8_1_put(float xi, Q81* y, int64_t i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    // native_mmvq.cu is built with --use_fast_math: abs/max/add are the .ftz forms and the division is div.approx.ftz
    // (the same arithmetic mid_chain_ada.cu spells out).  Below 9.0 q8_1_put writes those forms so its codes and
    // scales keep the bits of native_quantize_q8_1 on the same data; the Blackwell forms stay as they were.
    const auto abs_ftz = [](float a) { float r; asm("abs.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; };
    const auto max_ftz = [](float a, float b) { float r; asm("max.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; };
    const auto add_ftz = [](float a, float b) { float r; asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; };
    const auto div_ftz = [](float a, float b) { float r; asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; };
    float amax = abs_ftz(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = max_ftz(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum = add_ftz(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    }
    const float d = basalt::kernels::q8_1_finite(div_ftz(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float v = roundf(div_ftz(xi, d));
        q = (int8_t) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
    }
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = basalt::kernels::q8_1_ds(d, sum);
#else
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    y[i / 32].qs[i % 32] = basalt::kernels::q8_1_quant(xi, d, amax);
    if (i % 32 == 0) y[i / 32].ds = basalt::kernels::q8_1_ds(d, sum);
#endif
}

}  // namespace basalt::models::mistral5
