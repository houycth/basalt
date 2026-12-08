// src/kernels/cuda/fp8_gemm.cu - see include/basalt/kernels/fp8_gemm.hpp.  NInfer's row-scaled A8 TMA GEMM and its
// activation quantizer (ninfer src/ops/linear/kernels/fp8/fp8_a8.cu, fp8_a8_tma_mma.cuh; Apache-2.0).
#include "basalt/log.hpp"
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"

#include <cuda.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <type_traits>

namespace basalt::kernels {
namespace fp8_tma {

namespace {
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}
}  // namespace

TmaMap fp8_tma_map(const std::uint8_t* pointer, int rows, int k, int block_rows, int block_k) {
    CUtensorMap result{};
    const cuuint64_t dimensions[]{static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[]{static_cast<cuuint64_t>(k)};
    const cuuint32_t box[]{static_cast<cuuint32_t>(block_k), static_cast<cuuint32_t>(block_rows)};
    const cuuint32_t steps[]{1, 1};
    const auto swizzle = block_k == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    const EncodeFn f = encode_fn();
    // Copy the represented E4M3 bytes; the row scales remain explicit epilogue operands.
    if (f == nullptr || f(&result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(pointer), dimensions,
                          strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "fp8 gemm: FP8 TMA descriptor for [%d x %d] (box %d x %d) failed", rows, k, block_rows,
                     block_k);
        std::abort();
    }
    TmaMap m;
    std::memcpy(&m, &result, sizeof m);
    return m;
}

}  // namespace fp8_tma

namespace {
using namespace fp8_tma;

template <class In>
__device__ __forceinline__ float2 load_pair(const In* x, std::int64_t pair) {
    if constexpr (std::is_same_v<In, float>)
        return reinterpret_cast<const float2*>(x)[pair];
    else
        return bf16x2_bits_to_float2(reinterpret_cast<const std::uint32_t*>(x)[pair]);
}

// ninfer fp8_a8_quantize_kernel: one CTA a token, amax / 448 as the token's scale, E4M3 codes saturated.
template <class In, int Threads>
__global__ __launch_bounds__(Threads, 2) void fp8_a8_quantize_kernel(const In* __restrict__ input, int k,
                                                                     std::uint8_t* __restrict__ codes,
                                                                     float* __restrict__ scales) {
    constexpr int warps = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;
    const int token = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pairs_per_token = k / 2;
    const std::int64_t base = static_cast<std::int64_t>(token) * pairs_per_token;
    auto* output_pairs = reinterpret_cast<std::uint16_t*>(codes + static_cast<std::int64_t>(token) * k);
    float maximum = 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        maximum = fmaxf(maximum, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F;
    }
    __syncthreads();
    const float scale = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        output_pairs[pair] = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) scales[token] = scale;
}

struct LinearF32Output {
    float* data;
    std::int32_t rows;
    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * rows + row] = value;
    }
};

// The plain projection: NInfer's RTX 5090 tile tiers (32x64 for short windows, 64x128 mid, 128x128 bulk).
using Thin = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using Mid = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Bulk = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
// Bulk with exactly 256 rows into FP32 (the hyper-connection down product): 64-token tiles on four consumer warps, two
// CTAs a SM, a token tile's two row tiles launched next to each other (the second can find the activations in L2); the
// same K order per output
using Narrow = Fp8A8TmaMmaSchedule<64, 128, 128, 1, 4, 2, 2, Fp8MmaRaster::RowFast>;

// ---- below compute capability 9.0: the same projection without TMA -------------------------------------------------
// An E4M3 code is exactly an f16 value, so the codes decode to f16 on the way into shared memory and the products run on
// f16 mma (m16n8k16) with fp32 accumulation; the token's FP32 and the row's BF16 scales are applied once at the end, as
// the Blackwell forms do.  (8.9's own E4M3 mma aligns its products to a 14-bit window, too few bits for a W8A8 row:
// ADA_PORT_NOTES, "The dense stack".)
struct AdaOperands {
    const std::uint8_t* x;
    const std::uint8_t* w;
    const float* x_scales;
    const __nv_bfloat16* w_scales;
    int rows, k, tokens;
};
constexpr int kAdaBK = 128;   // values of K a stage carries (one 128-byte code row)

__device__ __forceinline__ unsigned ada_su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ada_ldsm4(unsigned& a, unsigned& b, unsigned& c, unsigned& d, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void ada_ldsm2(unsigned& a, unsigned& b, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
__device__ __forceinline__ void ada_mma_f16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// the 128-byte swizzle of a [rows][kAdaBK] f16 tile, as the tensor-map boxes are laid out for the byte forms
__device__ __forceinline__ int ada_sw(int row, int byte) {
    return row * (2 * kAdaBK) + (byte & ~127) + ((byte & 127) ^ ((row & 7) << 4));
}

template <class Output, int BT, int BR, int WT, int WR>
__global__ void __launch_bounds__(WT * WR * 32) fp8_gemm_ada_kernel(AdaOperands a, Output out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __trap();
#else
    constexpr int NC = WT * WR * 32, WTOK = BT / WT, WROW = BR / WR;
    constexpr int MT = WTOK / 16, MR = WROW / 8;
    static_assert(WTOK % 16 == 0 && WROW % 8 == 0);
    constexpr int ROWB = 2 * kAdaBK;           // bytes of an f16 row
    constexpr int ACTB = BT * ROWB, WB = BR * ROWB;
    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;                  // [2][BT][kAdaBK] f16 (ROWB bytes a row)
    unsigned char* wt = raw + 2 * ACTB;        // [2][BR][kAdaBK] f16
    static_assert(ACTB == BT * ROWB && WB == BR * ROWB, "the stage sizes");
    const int tok0 = (int) blockIdx.y * BT, row0 = (int) blockIdx.x * BR;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / WR, wrw = warp % WR;
    const bool any_tok = tok0 < a.tokens, any_row = row0 < a.rows;
    // stage st: the codes read as 16-byte chunks and decoded to f16 in shared (a chunk is 8 f16 pairs)
    auto load = [&](int kt, int st) {
        unsigned char* as = act + st * ACTB;
        unsigned char* ws = wt + st * WB;
        const int kb = kt * kAdaBK;
        for (int i = tid; i < BT * (kAdaBK / 16); i += NC) {
            const int r = i / (kAdaBK / 16), c = i - r * (kAdaBK / 16);
            const bool live = tok0 + r < a.tokens;
            const uint4 v = *reinterpret_cast<const uint4*>(a.x + (int64_t) (live ? tok0 + r : 0) * a.k + kb + c * 16);
            const unsigned short* codes = reinterpret_cast<const unsigned short*>(&v);
            // the swizzle moves 16-byte chunks: a chunk of 16 codes is 32 bytes of f16, two swizzled halves
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int half = p / 4;
                unsigned char* dst = as + ada_sw(r, c * 32 + half * 16) + (p % 4) * 4;
                const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(codes[p], __NV_E4M3);
                *reinterpret_cast<unsigned*>(dst) = *reinterpret_cast<const unsigned*>(&h);
            }
        }
        for (int i = tid; i < BR * (kAdaBK / 16); i += NC) {
            const int r = i / (kAdaBK / 16), c = i - r * (kAdaBK / 16);
            const bool live = row0 + r < a.rows;
            const uint4 v = *reinterpret_cast<const uint4*>(a.w + (int64_t) (live ? row0 + r : 0) * a.k + kb + c * 16);
            const unsigned short* codes = reinterpret_cast<const unsigned short*>(&v);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int half = p / 4;
                unsigned char* dst = ws + ada_sw(r, c * 32 + half * 16) + (p % 4) * 4;
                const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(codes[p], __NV_E4M3);
                *reinterpret_cast<unsigned*>(dst) = *reinterpret_cast<const unsigned*>(&h);
            }
        }
    };
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;
    const int ktiles = a.k / kAdaBK;
    float acc[MT][MR][4] = {};
    if (any_tok && any_row && ktiles > 0) {
        load(0, 0);
        __syncthreads();
        for (int kt = 0; kt < ktiles; ++kt) {
            const int st = kt & 1;
            if (kt + 1 < ktiles) {   // the next stage's codes, decoded beside this stage's products
                load(kt + 1, st ^ 1);
            }
            const unsigned char* as = act + st * ACTB;
            const unsigned char* ws = wt + st * WB;
            unsigned af[2][MT][4], bf[2][MR][2];
            auto fragments = [&](int ks, unsigned (&fa)[MT][4], unsigned (&fb)[MR][2]) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    ada_ldsm4(fa[mt][0], fa[mt][1], fa[mt][2], fa[mt][3],
                              ada_su(as + ada_sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
                for (int mr = 0; mr < MR; ++mr)
                    ada_ldsm2(fb[mr][0], fb[mr][1],
                              ada_su(ws + ada_sw(wrw * WROW + mr * 8 + b_row, ks * 32 + b_col)));
            };
            fragments(0, af[0], bf[0]);
#pragma unroll
            for (int ks = 0; ks < kAdaBK / 16; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < kAdaBK / 16) fragments(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr) ada_mma_f16(acc[mt][mr], af[slot][mt], bf[slot][mr][0], bf[slot][mr][1]);
            }
            __syncthreads();   // every lane has its fragments; the stage may be loaded again
        }
    }
    const int g = lane >> 2, c2 = 2 * (lane & 3);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wtk * WTOK + mt * 16 + g + h * 8;
            if (tk >= a.tokens) continue;
            const float xs = a.x_scales[tk];
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r = row0 + wrw * WROW + mr * 8 + c2;
                if (r >= a.rows) continue;
                const float ws0 = __bfloat162float(a.w_scales[r]), ws1 = __bfloat162float(a.w_scales[r + 1]);
                out.store(r, tk, __fmul_rn(__fmul_rn(acc[mt][mr][2 * h], xs), ws0));
                out.store(r + 1, tk, __fmul_rn(__fmul_rn(acc[mt][mr][2 * h + 1], xs), ws1));
            }
        }
#endif
}

// the current device has the TMA forms (compute capability 9.0)
bool fp8_tma_ok() {
    static std::atomic<signed char> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    signed char k = known[dev].load(std::memory_order_acquire);
    if (k == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        k = major >= 9 ? 2 : 1;
        known[dev].store(k, std::memory_order_release);
    }
    return k == 2;
}

template <class Output, int BT, int BR, int WT, int WR>
void launch_ada(const Fp8A8Operands& p, Output out, cudaStream_t s) {
    constexpr int smem = 2 * (BT + BR) * 2 * kAdaBK;
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) { basalt::log::error("basalt", "fp8 gemm: device out of range"); std::abort(); }
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(fp8_gemm_ada_kernel<Output, BT, BR, WT, WR>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) !=
            cudaSuccess) {
            basalt::log::error("basalt", "fp8 gemm: shared-memory opt-in failed");
            std::abort();
        }
        raised[dev].store(true, std::memory_order_release);
    }
    const AdaOperands a{p.x, p.codes, p.x_scales, p.scales, p.rows, p.k, p.tokens};
    const dim3 grid((unsigned) ((p.rows + BR - 1) / BR), (unsigned) ((p.tokens + BT - 1) / BT));
    fp8_gemm_ada_kernel<Output, BT, BR, WT, WR><<<grid, WT * WR * 32, smem, s>>>(a, out);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

template <class Output>
void gemm(const Fp8A8Gemm& g, Output out, cudaStream_t s) {
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    if (!fp8_tma_ok()) {
        // 128 x 64 tiles for long windows, 64 x 64 for the rest, 32 x 64 for a few tokens
        if (g.tokens <= 32) return launch_ada<Output, 32, 64, 2, 2>(p, out, s);
        if (g.tokens <= 128) return launch_ada<Output, 64, 64, 2, 2>(p, out, s);
        return launch_ada<Output, 128, 64, 4, 2>(p, out, s);
    }
    if (g.tokens <= 32 || g.rows % 128 != 0)
        launch_fp8_a8_tma_mma<Thin>(p, out, LinearIdentityEpilogue{}, s);
    else if (g.tokens <= 256)
        launch_fp8_a8_tma_mma<Mid>(p, out, LinearIdentityEpilogue{}, s);
    else if constexpr (std::is_same_v<Output, LinearF32Output>) {
        if (g.rows == 256)
            launch_fp8_a8_tma_mma<Narrow>(p, out, LinearIdentityEpilogue{}, s);
        else
            launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
    } else
        launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
}

void check(const Fp8A8Gemm& g) {
    if (g.x == nullptr || g.x_scales == nullptr || g.w == nullptr || g.w_scales == nullptr || g.tokens <= 0 ||
        g.k % 128 != 0 || g.rows % 64 != 0) {
        basalt::log::error("basalt", "fp8 gemm: invalid operands (rows %d, k %d, tokens %d)", g.rows, g.k, g.tokens);
        std::abort();
    }
}
}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<__nv_bfloat16, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<float, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check(g);
    gemm(g, LinearBf16Output{reinterpret_cast<__nv_bfloat16*>(y), g.rows}, (cudaStream_t) stream);
}

void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    check(g);
    gemm(g, LinearF32Output{y, g.rows}, (cudaStream_t) stream);
}

void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream_) {
    check(g);
    if (!fp8_tma_ok()) {   // the gate|up halves meet only in the TMA epilogue: no Ada form yet (ADA_PORT_NOTES)
        basalt::log::error("basalt", "fp8 gemm: the A8 SwiGLU product needs compute capability 9.0");
        std::abort();
    }
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const LinearBf16Output out{reinterpret_cast<__nv_bfloat16*>(y), g.rows / 2};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, SwiGluTokenMajorMmaRows<S>{});
        return;
    }
    const auto launch = [&]<class Schedule> {
        using S = Schedule;
        launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr, SwiGluTokenMajorMmaRows<S>{});
    };
    if (g.tokens <= 256)
        launch.template operator()<Fp8A8TmaMmaSchedule<32, 64, 128, 2, 2, 2, 2>>();
    else if (g.tokens <= 512)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 4, 2, 2>>();
    else if (g.tokens < 2048)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>>();
    else
        launch.template operator()<Fp8A8TmaMmaSchedule<128, 128, 128, 4, 4, 2, 1>>();
}

void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream_) {
    check(g);
    if (!fp8_tma_ok()) {   // the beta/routed join is the TMA epilogue's: no Ada form yet (ADA_PORT_NOTES)
        basalt::log::error("basalt", "fp8 gemm: the A8 shared down product needs compute capability 9.0");
        std::abort();
    }
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const SharedF32Output out{y, beta, routed, g.rows};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SharedA8Epilogue{}, stream);
    } else if (g.tokens <= 256) {
        using S = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    } else {
        using S = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    }
}

}  // namespace basalt::kernels
