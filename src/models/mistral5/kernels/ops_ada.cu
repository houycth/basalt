// src/models/mistral5/kernels/ops_ada.cu - the prompt scan for cards below compute capability 9.0 (no bulk copies or
// mbarriers): the same recurrence as ops.cu's gdp_scan_prompt_kernel, staging one row in shared memory from ordinary
// loads, with all four consumer warps copying and a __syncthreads() on each side.  The arithmetic and the order of every
// sum are the TMA form's, so a row's output and state keep its bits.
#include "basalt/models/mistral5/kernels.hpp"
#include "ops_internal.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"

#include <cuda_runtime.h>

#include <atomic>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

constexpr int kScanRec = 16;
constexpr int kScanBlkWarps = 4;
constexpr int kScanRowsWarp = 4;
constexpr int kScanBlkRows = kScanBlkWarps * kScanRowsWarp;

template <int N>
__global__ void __launch_bounds__(kScanBlkWarps * 32) gdp_scan_prompt_ada_kernel(
    const float* __restrict__ conv, int64_t ld, const float* __restrict__ ab, int64_t ld_ab,
    const float* __restrict__ state, float* __restrict__ state_out, int rows, int heads, float* __restrict__ out) {
    constexpr int RS = kGdpK * (1 + N) + kScanRec + N * kScanBlkRows;
    constexpr int REC = kGdpK * (1 + N), VOFF = REC + kScanRec;
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && RS % 4 == 0, "a row's staging");
    extern __shared__ __align__(16) float stage[];
    bk::pdl_wait();
    const int tid = threadIdx.x, lane = tid & 31, wl = tid >> 5, part = lane & 7, rl = lane >> 3;
    const int h = blockIdx.x / (kGdpV / kScanBlkRows), v0 = blockIdx.x % (kGdpV / kScanBlkRows) * kScanBlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int vl = wl * kScanRowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < rows; ++r) {
        const float* c_h = conv + h * kGdpK + (size_t) r * ld;
        const float* c_q = conv + qc + h * N * kGdpK + (size_t) r * ld;
        const float* ab_h = ab + heads * (1 + N) + h * kScanRec + (size_t) r * ld_ab;
        for (int i = tid; i < kGdpK; i += kScanBlkWarps * 32) stage[i] = c_h[i];
        for (int i = tid; i < N * kGdpK; i += kScanBlkWarps * 32) stage[kGdpK + i] = c_q[i];
        for (int i = tid; i < kScanRec; i += kScanBlkWarps * 32) stage[REC + i] = ab_h[i];
        for (int i = tid; i < N * kScanBlkRows; i += kScanBlkWarps * 32) {
            const int j = i / kScanBlkRows, off = i - j * kScanBlkRows;
            stage[VOFF + i] = conv[qc + kc + (h * N + j) * kGdpV + v0 + off + (size_t) r * ld];
        }
        __syncthreads();
        const float* row = stage;
        float sc[kScanRec];
#pragma unroll
        for (int i = 0; i < kScanRec / 4; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(row + REC + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        float values[N];
#pragma unroll
        for (int j = 0; j < N; ++j) values[j] = row[VOFF + j * kScanBlkRows + vl];
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (j == N ? 0 : 1 + j) + (c * 8 + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (values[j] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (1 + j) + (c * 8 + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

}  // namespace

bool device_below_sm90() {
    static std::atomic<int> cached[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return true;
    if (dev >= 0 && dev < 64) {
        const int m = cached[dev].load(std::memory_order_relaxed);
        if (m != 0) return m < 9;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        cudaGetLastError();
        return true;
    }
    if (dev >= 0 && dev < 64 && major != 0) cached[dev].store(major, std::memory_order_relaxed);
    return major < 9;
}

void gdp_scan_prompt_ada(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state,
                         float* state_out, int rows, int heads, int n, float* out, void* stream) {
    const dim3 grid((unsigned) (heads * (kGdpV / kScanBlkRows)));
    const cudaStream_t st = (cudaStream_t) stream;
    const auto go = [&](auto kernel, int np) {
        const size_t smem = (size_t) (kGdpK * (1 + np) + kScanRec + np * kScanBlkRows) * sizeof(float);
        bk::launch_pdl(kernel, grid, dim3(kScanBlkWarps * 32), smem, st, conv, ld, ab, ld_ab, state, state_out, rows, heads, out);
    };
    switch (n) {
    case 1: go(gdp_scan_prompt_ada_kernel<1>, 1); break;
    case 2: go(gdp_scan_prompt_ada_kernel<2>, 2); break;
    case 3: go(gdp_scan_prompt_ada_kernel<3>, 3); break;
    case 4: go(gdp_scan_prompt_ada_kernel<4>, 4); break;
    default: basalt::throw_runtime("mistral5 gdp_scan_prompt: 1 to 4 Householder steps");
    }
}

}  // namespace basalt::models::mistral5
