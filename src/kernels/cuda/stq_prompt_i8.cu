// src/kernels/cuda/stq_prompt_i8.cu - Ada sm_89 INT8 STQ-Trellis (PAIR1) prompt path for Muse Glimmer's
// dense projections:
//   - Activations: Hadamard-128 input * suh, then per-token per-128-K symmetric int8 quantization:
//       s_a = amax / 127, q_a = clamp(rint(x / s_a), -127, 127) (amax == 0 -> s_a = 0, q_a = 0).
//     Codes are stored row-major int8 [mat][M][K] in the explicit StqPromptScratch::i8_in / i8_down views; scales are
//     stored in inv_in / inv_down at [(mat * (K/128) + block) * M + token].
//   - Weights: PAIR1 decoded on the fly in registers and quantized with fixed s_w = 1/31, q_w = clamp(rint(w * 31),
//     -127, 127). |w| <= 4 so |q_w| <= 124. Decoded int8 rows are shared by all four token-quarter warps (one decode per
//     CTA instead of four) in a 128-byte-swizzled [64 rows][128 K] shared tile.
//   - GEMM: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 with A = 128 tokens (ldmatrix.x4) and B = 64 output rows
//     (ldmatrix.x2, column-major logical B = row-major weight rows). Each 128-K block's exact int32 accumulator is folded
//     into FP32 in K-block order: acc_f32 += (float)acc_i32 * (s_a * s_w). One block sum is at most 128*127*124 ~ 2.0e6,
//     far inside int32. Row invariance follows: a token's codes and every block's reduction depend on that token alone.
//   - Tile: 64 rows x 128 tokens per CTA, 256 threads (8 warps = 4 token quarters x 2 row halves), double-buffered
//     activation (2 x 16 KiB) and decoded-weight (2 x 8 KiB) stages = 48 KiB dynamic shared memory. The input, fused
//     RMS norm, SwiGLU/down-input transform and output Hadamard * svh stages match stq_prompt.cu's FP16 path.
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::kernels::stq_detail {
namespace {

namespace bk = basalt::kernels;

constexpr int kI8Threads = 512;             // 16 warps: 8 token quarters x 2 row halves
constexpr int kI8TileT = 256;               // tokens per CTA tile
constexpr int kI8AStage = kI8TileT * 128;   // 32 KiB: 256 tokens x 128 K int8
constexpr int kI8WStage = 64 * 128;         // 8 KiB: 64 rows x 128 K int8
constexpr int kI8SmemBytes = 2 * kI8AStage + 2 * kI8WStage;   // 80 KiB
constexpr float kI8WeightScale = 1.0f / 31.0f;

void check_cuda_i8(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ int sw128(int row, int byte) { return row * 128 + (byte ^ ((row & 7) << 4)); }
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma_i8(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Per-128-value symmetric int8 quantization by a 128-thread group (tx = 0..127). Codes are written row-major at
// dst[row * K + blk * 128 + tx] and the scale at inv[(mat * (K/128) + blk) * M + token]. `smax` is 4 floats.
__device__ __forceinline__ void quant128_i8(float v, float* smax, int8_t* codes, float* inv, int mat, int token,
                                            int M, int K, int blk, unsigned tx) {
    const int warp = (int) tx >> 5, lane = (int) tx & 31;
    float mx = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[warp] = mx;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    const bool live = amax >= 0x1p-100f;
    const float s_a = live ? amax / 127.0f : 0.0f;
    const float inv_s = s_a > 0.0f ? 1.0f / s_a : 0.0f;
    int q = live ? __float2int_rn(v * inv_s) : 0;
    q = max(-127, min(127, q));
    const size_t row = (size_t) mat * (size_t) M + (size_t) token;
    codes[row * (size_t) K + (size_t) blk * kHad + (size_t) tx] = (int8_t) q;
    if (tx == 0) inv[((size_t) mat * (size_t) (K / kHad) + (size_t) blk) * (size_t) M + (size_t) token] = s_a;
    __syncthreads();
}

// ---- Stage 1: input Hadamard-128 + int8 quantization ---------------------------------------------------------------

__global__ void __launch_bounds__(kHad) stq_prompt_i8_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                                const uint16_t* suh1, int8_t* codes, float* inv,
                                                                int K, int M) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int nb = K / kHad;
    const int m = (int) blockIdx.x / nb, b = (int) blockIdx.x % nb;
    const int t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int i = b * kHad + i128;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, i128);
    quant128_i8(v, smax, codes, inv, m, t, M, K, b, (unsigned) i128);
}

// Fused FP32 RMS norm + gate/up input Hadamard-128 + int8 quantization (1024 threads = 8 groups of 128).
__global__ void __launch_bounds__(1024) stq_prompt_norm_i8_in_kernel(const float* x, const float* norm_w, float eps,
                                                                     const uint16_t* suh0, const uint16_t* suh1,
                                                                     int8_t* codes, float* inv, int K, int M) {
    __shared__ float part[32];
    __shared__ float inv_s;
    __shared__ float sm[8][kHad];
    __shared__ float smax[8][4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const float* xr = x + (size_t) t * (size_t) K;
    float xv[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = xr[(size_t) blk * kHad + (size_t) i128];
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.0f;
        }
    }
    float wsum = ss;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
    if ((tid & 31) == 0) part[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) s += part[i];
        inv_s = 1.0f / sqrtf(s / (float) K + eps);
    }
    __syncthreads();
    const float inv_rms = inv_s;
    const int n_mat = suh1 ? 2 : 1;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const int idx = live ? (blk * kHad + i128) : 0;
        const float xn = live ? (xv[j] * inv_rms * norm_w[idx]) : 0.0f;
        for (int m = 0; m < n_mat; ++m) {
            const uint16_t* suh = m == 0 ? suh0 : suh1;
            const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.0f;
            const float vh = fwht128(xn * sv, sm[grp], i128);
            const int w = i128 >> 5, lane = i128 & 31;
            float mx = fabsf(vh);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) smax[grp][w] = mx;
            __syncthreads();
            if (live) {
                const float amax = fmaxf(fmaxf(smax[grp][0], smax[grp][1]), fmaxf(smax[grp][2], smax[grp][3]));
                const bool nz = amax >= 0x1p-100f;
                const float s_a = nz ? amax / 127.0f : 0.0f;
                const float inv_a = s_a > 0.0f ? 1.0f / s_a : 0.0f;
                int q = nz ? __float2int_rn(vh * inv_a) : 0;
                q = max(-127, min(127, q));
                const size_t row = (size_t) m * (size_t) M + (size_t) t;
                codes[row * (size_t) K + (size_t) blk * kHad + (size_t) i128] = (int8_t) q;
                if (i128 == 0)
                    inv[((size_t) m * (size_t) nb + (size_t) blk) * (size_t) M + (size_t) t] = s_a;
            }
            __syncthreads();
        }
    }
}

// ---- Stage 2: 64 rows x 128 tokens INT8 GEMM, 8 warps, double-buffered activation and decoded-weight tiles -----------

struct I8PromptGemmArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const int8_t* act;
    const float* inv;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1, cw_mask0, cw_mask1;
};

template<int N>
struct StaticI8Policy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const I8PromptGemmArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const I8PromptGemmArgs& a,
                                                int m, uint32_t (&af)[4]) {
        lw.frag(w, m == 0 ? a.cw_mask0 : a.cw_mask1, af);
    }
};
template<int KIND>
struct DynI8Policy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const I8PromptGemmArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const I8PromptGemmArgs& a,
                                                int m, uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, m == 0 ? a.cw_mask0 : a.cw_mask1, af);
    }
};

template<class Policy>
__device__ __forceinline__ void i8_prompt_gemm_stage(const I8PromptGemmArgs& a, unsigned bx, unsigned by, unsigned tx,
                                                     uint8_t* smem) {
    using LW = typename Policy::LW;
    bk::pdl_wait();
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tid = (int) tx, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);
    const int n_tiles = a.strip_rows / 64;
    const int m = (int) bx / n_tiles;
    const int block_n = (int) bx % n_tiles;
    const int block_m = (int) by;
    const int nb = a.K / kHad, kt_n = a.K / 16;
    const int pb0 = (a.row0 >> 5) + 2 * block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int8_t* acodes_m = a.act + (size_t) m * (size_t) a.M * (size_t) a.K;

    uint8_t* const as_stage[2] = {smem, smem + kI8AStage};
    uint8_t* const ws_stage[2] = {smem + 2 * kI8AStage, smem + 2 * kI8AStage + kI8WStage};

    // All 512 threads decode 64 rows x 128 K: warp -> 16-row subblock (rh) and a pair of its 8 k16 tiles.
    const int dec_rh = warp >> 2;          // 0..3: 16-row subblock inside the 64-row tile
    const int dec_kt_pair = warp & 3;      // pair 0..3: k16 tiles 2*pair, 2*pair+1
    const int dec_pb = pb0 + (dec_rh >> 1);
    const int dec_sub = dec_rh & 1;
    const uint32_t* const dec_base = wbase + (size_t) dec_pb * (size_t) kt_n * (size_t) n + (size_t) dec_sub * (size_t) W;

    const auto decode_weight_tile = [&](int b, int j, uint8_t* ws_dst) {
        const int kl = dec_kt_pair * 2 + j;
        const uint32_t* wp = dec_base + (size_t) (b * 8 + kl) * (size_t) n;
        uint32_t w0[LW::NW], af[4];
#pragma unroll
        for (int k = 0; k < LW::NW; ++k) w0[k] = wp[lw.idx[k]];
        Policy::frag(lw, w0, a, m, af);
        const auto store_pair = [&](uint32_t packed, int row, int byte_in_tile) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&packed));
            const int q0 = max(-127, min(127, __float2int_rn(f.x * 31.0f)));
            const int q1 = max(-127, min(127, __float2int_rn(f.y * 31.0f)));
            const uint16_t p = (uint16_t) ((q0 & 0xff) | ((q1 & 0xff) << 8));
            *reinterpret_cast<uint16_t*>(ws_dst + sw128(row, byte_in_tile)) = p;
        };
        const int r0 = dec_rh * 16 + g, r8 = r0 + 8;
        // A-fragment order from PairWin: af[0]=row g K(2t,2t+1), af[1]=row g+8 same K, af[2]=row g K+8,
        // af[3]=row g+8 K+8. Quantize both halves to int8 and place in the row-major swizzled B tile.
        store_pair(af[0], r0, kl * 16 + 2 * tig);
        store_pair(af[1], r8, kl * 16 + 2 * tig);
        store_pair(af[2], r0, kl * 16 + 8 + 2 * tig);
        store_pair(af[3], r8, kl * 16 + 8 + 2 * tig);
    };

    const auto load_acts = [&](int b, uint8_t* as_dst) {
        // 256 tokens x 128 bytes = 2048 16-byte chunks; 4 cp.async.cg per thread.
        const int8_t* src_m = acodes_m + (size_t) b * 128u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int chunk = tid + k * kI8Threads;
            const int r = chunk >> 3, q = chunk & 7;
            const int tok = min(block_m * kI8TileT + r, a.M - 1);
            cp_async_cg_16(as_dst + sw128(r, q * 16), src_m + (size_t) tok * (size_t) a.K + (size_t) q * 16);
        }
        cp_async_commit();
    };

    if (nb > 0) {
        load_acts(0, as_stage[0]);
#pragma unroll
        for (int j = 0; j < 2; ++j) decode_weight_tile(0, j, ws_stage[0]);
        cp_async_wait<0>();
        __syncthreads();
    }
    bk::pdl_launch_dependents();

    float rh[2][2][4][2] = {};   // [mt token 16][mh +0/+8][mr 8-row tile][nc col pair]
    const int wm = warp & 7, wn = warp >> 3;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 16;
    int stage = 0;
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const bool has_next = b + 1 < nb;
        const int next = stage ^ 1;
        if (has_next) load_acts(b + 1, as_stage[next]);
        const uint8_t* as = as_stage[stage];
        const uint8_t* ws = ws_stage[stage];
        int acc[2][4][4] = {};
#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            unsigned af[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                      smem_u32(as + sw128(wm * 32 + mt * 16 + a_row, ks * 32 + a_col)));
            unsigned bf[4][2];
#pragma unroll
            for (int mr = 0; mr < 4; ++mr)
                ldsm2(bf[mr][0], bf[mr][1],
                      smem_u32(ws + sw128(wn * 32 + mr * 8 + b_row, ks * 32 + b_col)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int mr = 0; mr < 4; ++mr)
                    mma_i8(acc[mt][mr], af[mt], bf[mr][0], bf[mr][1]);
            // Interleave the next block's weight decode with this block's MMA issue so the tensor pipe runs while
            // the warp quantizes trellis fragments for the next stage (shared writes stay in the other stage).
            if (has_next && ks < 2) decode_weight_tile(b + 1, ks, ws_stage[next]);
        }
        const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
        float sc[2][2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int tok = min(block_m * kI8TileT + wm * 32 + mt * 16 + mh * 8 + g, a.M - 1);
                sc[mt][mh] = inv_b[tok] * kI8WeightScale;
            }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int mr = 0; mr < 4; ++mr) {
                rh[mt][0][mr][0] = fmaf((float) acc[mt][mr][0], sc[mt][0], rh[mt][0][mr][0]);
                rh[mt][0][mr][1] = fmaf((float) acc[mt][mr][1], sc[mt][0], rh[mt][0][mr][1]);
                rh[mt][1][mr][0] = fmaf((float) acc[mt][mr][2], sc[mt][1], rh[mt][1][mr][0]);
                rh[mt][1][mr][1] = fmaf((float) acc[mt][mr][3], sc[mt][1], rh[mt][1][mr][1]);
            }
        if (has_next) cp_async_wait<0>();
        __syncthreads();   // next activation tile / decoded weights visible, current stage reads finished
        stage ^= 1;
    }

    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int tok = block_m * kI8TileT + wm * 32 + mt * 16 + mh * 8 + g;
            if (tok >= a.M) continue;
#pragma unroll
            for (int mr = 0; mr < 4; ++mr) {
                const int row = block_n * 64 + wn * 32 + mr * 8 + 2 * tig;
                om[(size_t) tok * (size_t) a.ld_y + (size_t) row] = rh[mt][mh][mr][0];
                om[(size_t) tok * (size_t) a.ld_y + (size_t) row + 1] = rh[mt][mh][mr][1];
            }
        }
    __syncthreads();
}

template<class Policy>
__global__ void __launch_bounds__(kI8Threads, 1) stq_prompt_i8_gemm_kernel(I8PromptGemmArgs a) {
    extern __shared__ __align__(16) uint8_t smem[];
    i8_prompt_gemm_stage<Policy>(a, blockIdx.x, blockIdx.y, threadIdx.x, smem);
}

// ---- Stage 3: output Hadamard-128 * svh and int8 SwiGLU/down-input transform ----------------------------------------

__global__ void __launch_bounds__(kHad) stq_prompt_i8_out_inplace_kernel(float* y, const uint16_t* svh, int64_t ld_y) {
    __shared__ float sm[kHad];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y, i = (int) blockIdx.x * kHad + (int) threadIdx.x;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) i;
    *p = fwht128(*p, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[i]));
}

__global__ void __launch_bounds__(kHad) stq_prompt_i8_swiglu_strip_kernel(
    const float* ug, const float* uu, const uint16_t* svh_g, const uint16_t* svh_u, int row0, int strip_rows,
    int total_rows, int M, float* y_f32, uint16_t* act_h, const uint16_t* down_suh, int8_t* down_codes,
    float* down_inv) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = fwht128(ug[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(uu[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
        quant128_i8(dv, smax, down_codes, down_inv, 0, t, M, total_rows, (row0 / kHad) + (int) blockIdx.x,
                    (unsigned) threadIdx.x);
    }
}

I8PromptGemmArgs make_i8_args(const StqDenseMat& m0, const StqDenseMat* m1, const int8_t* act, const float* inv,
                              float* out, int64_t ld_y, int M, int row0, int strip_rows) {
    const PairRow pr = pair_row(m0.rate_n);
    I8PromptGemmArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.act = act;
    a.inv = inv;
    a.out = out;
    a.ld_y = ld_y;
    a.K = (int) m0.K;
    a.M = M;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    a.cw_mask0 = pair_cw_mask(m0.window);
    a.cw_mask1 = pair_cw_mask(m1 ? m1->window : m0.window);
    return a;
}

template<class Policy>
void launch_i8_kernel(const I8PromptGemmArgs& a, cudaStream_t st) {
    const dim3 grd((unsigned) (a.n_mat * (a.strip_rows / 64)), (unsigned) ((a.M + kI8TileT - 1) / kI8TileT));
    const dim3 blk(kI8Threads);
    const auto kernel = stq_prompt_i8_gemm_kernel<Policy>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kI8SmemBytes);
    bk::launch_pdl(kernel, grd, blk, (size_t) kI8SmemBytes, st, a);
    check_cuda_i8("stq_prompt_i8_gemm");
}

void launch_i8_gemm(const I8PromptGemmArgs& a, cudaStream_t st) {
    switch (a.n) {
        case 40: launch_i8_kernel<StaticI8Policy<40>>(a, st); break;
        case 48: launch_i8_kernel<StaticI8Policy<48>>(a, st); break;
        case 56: launch_i8_kernel<StaticI8Policy<56>>(a, st); break;
        case 64: launch_i8_kernel<StaticI8Policy<64>>(a, st); break;
        default:
            if (a.n <= 42) launch_i8_kernel<DynI8Policy<1>>(a, st);
            else launch_i8_kernel<DynI8Policy<2>>(a, st);
            break;
    }
}

void out_inplace_i8(float* y, const uint16_t* svh, int64_t ld_y, int rows, int M, cudaStream_t st) {
    bk::launch_pdl(stq_prompt_i8_out_inplace_kernel, dim3((unsigned) (rows / kHad), (unsigned) M), dim3(kHad), 0, st, y,
                   svh, ld_y);
    check_cuda_i8("stq_prompt_i8_out_inplace");
}

void run_swiglu_i8_impl(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                        const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h, const uint16_t* down_suh,
                        int8_t* down_codes, float* down_inv, const StqPromptScratch& sc, cudaStream_t st) {
    const int K = (int) gate.K;
    if (norm_w) {
        bk::launch_pdl(stq_prompt_norm_i8_in_kernel, dim3((unsigned) M), dim3(1024), 0, st, static_cast<const float*>(x),
                       norm_w, eps, gate.suh, up.suh, sc.i8_in, sc.inv_in, K, M);
        check_cuda_i8("stq_prompt_norm_i8_in");
    } else {
        bk::launch_pdl(stq_prompt_i8_in_kernel, dim3((unsigned) (2 * (K / kHad)), (unsigned) M), dim3(kHad), 0, st, x,
                       x_bf16, gate.suh, up.suh, sc.i8_in, sc.inv_in, K, M);
        check_cuda_i8("stq_prompt_i8_in_gu");
    }
    const int F = (int) gate.rows;
    for (int f0 = 0; f0 < F; f0 += StqPromptScratch::kStripRows) {
        const int strip = std::min(StqPromptScratch::kStripRows, F - f0);
        float* ug = sc.u_gu;
        float* uu = sc.u_gu + (size_t) M * (size_t) strip;
        if (gate.rate_n == up.rate_n) {
            launch_i8_gemm(make_i8_args(gate, &up, sc.i8_in, sc.inv_in, sc.u_gu, strip, M, f0, strip), st);
        } else {
            launch_i8_gemm(make_i8_args(gate, nullptr, sc.i8_in, sc.inv_in, ug, strip, M, f0, strip), st);
            launch_i8_gemm(make_i8_args(up, nullptr, sc.i8_in + (size_t) M * (size_t) K,
                                        sc.inv_in + (size_t) M * (size_t) (K / kHad), uu, strip, M, f0, strip),
                           st);
        }
        bk::launch_pdl(stq_prompt_i8_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0,
                       st, ug, uu, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_codes, down_inv);
        check_cuda_i8("stq_prompt_i8_swiglu_strip");
    }
}

}  // namespace

void stq_prompt_i8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                        const StqPromptScratch& sc, cudaStream_t st) {
    const bool use_wide = m.K > sc.max_e;
    if (use_wide && m.K > sc.max_f) throw std::invalid_argument("stq_prompt_i8_gemm: K exceeds scratch");
    int8_t* codes = use_wide ? sc.i8_down : sc.i8_in;
    float* inv = use_wide ? sc.inv_down : sc.inv_in;
    bk::launch_pdl(stq_prompt_i8_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) M), dim3(kHad), 0, st, x, x_bf16,
                   m.suh, m.suh, codes, inv, (int) m.K, M);
    check_cuda_i8("stq_prompt_i8_in");
    launch_i8_gemm(make_i8_args(m, nullptr, codes, inv, y, ld_y, M, 0, (int) m.rows), st);
    out_inplace_i8(y, m.svh, ld_y, (int) m.rows, M, st);
}

void stq_prompt_i8_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                          uint16_t* act_h, int M, const StqPromptScratch& sc, cudaStream_t st) {
    run_swiglu_i8_impl(gate, up, x, x_bf16, nullptr, 0.0f, M, y_f32, act_h, nullptr, nullptr, nullptr, sc, st);
}

void stq_prompt_i8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                       bool x_bf16, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                       const StqPromptScratch& sc, cudaStream_t st) {
    run_swiglu_i8_impl(gate, up, x, x_bf16, norm_w, eps, M, nullptr, nullptr, down.suh, sc.i8_down, sc.inv_down, sc, st);
    launch_i8_gemm(make_i8_args(down, nullptr, sc.i8_down, sc.inv_down, y, ld_y, M, 0, (int) down.rows), st);
    out_inplace_i8(y, down.svh, ld_y, (int) down.rows, M, st);
}

}  // namespace basalt::kernels::stq_detail
