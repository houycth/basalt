// src/models/museglimmer/kernels/stq_prompt_internal.cuh - internal declarations shared between stq_prompt.cu
// (FP16->FP32 / FP16->FP16 prompt GEMMs and mode dispatch) and stq_prompt_mxfp8.cu (Blackwell mxf8f6f4 MXFP8 prompt).
#pragma once

#include "basalt/models/museglimmer/stq_dense.hpp"
#include "stq_pair_common.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::museglimmer::stq_detail {

/// The block-scaled mxf8f6f4 prompt kernels need Blackwell compute capability 12.0 (12.x; checked as major and minor).
/// Below it the prompt path runs the FP16-based kernels (the same trellis weights, decoded against the same slabs).
inline bool stq_mxfp8_available() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return major == 12 && minor <= 1;
}

/// Configures dynamic shared memory attributes for MXFP8 prompt kernels on the current device (before graph capture).
void stq_prompt_mxfp8_prepare_device();

/// Single-matrix MXFP8 prompt GEMM: y[M][ld_y] = (W * x)^T with fused output Hadamard-128 * svh epilogue.
void stq_prompt_mxfp8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st);

/// Fused gate + up + SwiGLU using MXFP8 (mxf8f6f4) in L2-friendly kStripRows strips.
void stq_prompt_mxfp8_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                             uint16_t* act_h, int M, const StqPromptScratch& sc, cudaStream_t st);

/// Fused dense STQ prompt MLP using MXFP8 (mxf8f6f4). When `norm_w` is non-null, fuses FP32 RMS norm directly into
/// gate+up input Hadamard + MXFP8 quantization without materializing [M][E] normed FP32 activations.
void stq_prompt_mxfp8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                          bool x_bf16, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                          const StqPromptScratch& sc, cudaStream_t st);

/// Ada sm_89 INT8 prompt GEMM: per-128-K int8 activations (s_a = amax/127) x int8 PAIR1 weights (s_w = 1/31), exact
/// int32 m16n8k32 block sums folded into FP32 in K-block order. See stq_prompt_i8.cu for the full convention.
void stq_prompt_i8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                        const StqPromptScratch& sc, cudaStream_t st);
void stq_prompt_i8_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                          uint16_t* act_h, int M, const StqPromptScratch& sc, cudaStream_t st);
void stq_prompt_i8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                       bool x_bf16, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                       const StqPromptScratch& sc, cudaStream_t st);

}  // namespace basalt::models::museglimmer::stq_detail
