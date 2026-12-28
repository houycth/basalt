// src/prefill/fp4_dense.cu - see include/basalt/prefill/fp4_dense.hpp.
// The tile structure follows Infernix's nvfp4_a4_tma_kernel (src/ops/linear/nvfp4/nvfp4_a4_tma.cuh, nvfp4_schedule.cuh,
// src/ops/common/mbarrier.cuh, mma.cuh): TMA loads into a mbarrier full/empty pipeline, a producer warpgroup beside
// eight consumer warps (setmaxnreg), the block-scaled m16n8k64 MMA, 128 weight rows x 128 or 256 tokens x K 128 per stage,
// token tiles walking fastest so the CTAs that run together share a weight tile.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
//
// BF16 outputs (SwiGLU's H, the down product's residual add) leave through shared memory: once the K loop is over, the
// code stages' memory is the block's output tile, slabs of 64 rows x BT tokens in the 128-byte swizzle (the eight
// tokens a warp instruction touches fall in different banks).  An Add's residual slabs come in by TMA (their lines
// asked for a few stages before the K loop ends), the consumers write their rounded values into the tile and TMA
// stores write it out, so no thread waits on a load or a store of its own; the tile's token scales are copied into
// shared memory at the block's start for the same reason.  FP32 outputs go straight from the accumulators.
//
// Compute capability 8.9 has no FP4 tensor cores, TMA or mbarrier transaction counts: there kernel_ada runs the product on
// the FP8 tensor cores, one scale group per instruction (see its comment), and the quantizer rounds to E2M1 without the
// FP4 convert.
#include "basalt/prefill/fp4_dense.hpp"
#include "fp4_dense_quant.hpp"

#include "basalt/kernels/silu.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "basalt/log.hpp"

// the device pass is below compute capability 9.0 (8.9): the TMA kernel traps and kernel_ada has its body
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define FP4_ADA_PASS 1
#endif

namespace basalt::prefill::fp4_dense {
namespace {

constexpr int kBT = 256;                  // tokens per packed scale tile and full block
constexpr int kBR = 128;                  // weight rows per block (SwiGLU: 64 gate rows and the same 64 up rows)
constexpr int kStages = 3;
constexpr int kConsumerWarps = 8;         // 4 token quarters x 2 row halves
constexpr int kProducerThreads = 128;     // one warpgroup, so setmaxnreg can move registers to the consumers
constexpr int kThreads = kConsumerWarps * 32 + kProducerThreads;
constexpr int kWarpRows = kBR / 2;
constexpr int kMmaRows = kWarpRows / 8;
constexpr int kK64 = 2;                   // 64-value MMA steps per stage (stage K = 128)
constexpr int kScaleSlots = (kStages + 2) / 2;   // an activation scale tile (256 values) serves two stages
constexpr int kScaleTileBytes = kBT * 16;        // 256 tokens x 16 groups

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fp4 dense: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ------------------------------------------------------------------------------------------------- device

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

#ifndef FP4_ADA_PASS   // the TMA kernel's helpers (its body is a trap in an 8.9 pass)

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_loop_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n"
                 :
                 : "r"(smem_addr(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
// Each thread that read a stage with generic-proxy loads orders them before the async-proxy refill (the empty arrive
// alone orders them only against generic writes).
__device__ __forceinline__ void fence_reads_before_refill() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(bar))
                 : "memory");
}

// The tile at `src` out to the map at (c0, c1); stores_read waits until every store issued has read its tile (the block
// may then end).
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, int c0, int c1, const void* src) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :
                 : "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(src))
                 : "memory");
}
__device__ __forceinline__ void stores_read() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

// 16 bytes to shared memory, the first `n` of them from src and zeros after
__device__ __forceinline__ void cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_addr(dst)), "l"(src), "r"(n) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                        unsigned sfb) {
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                   "r"(sfb), "h"(kId), "h"(kId));
}

#endif

// A tensor map as a kernel argument: the descriptor type is aligned more strictly than the hardware needs on newer
// toolkits and a by-value argument with that alignment is not representable on every host compiler, so the argument
// carries the bytes at the boundary the hardware requires and the kernel reads them as descriptors.
struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");

struct Params {
    TmaDesc a_codes, a_scales, b_codes[2], b_scales[2];
    TmaDesc out;          // the BF16 output rows (SwiGLU's H, a BF16 product's rows or the BF16 add's residual)
    const float* gs;
    const float* ws[2];   // the matrix scales (SwiGLU: gate, up)
    float* dst;           // the plain product's output (FP32, or BF16 under BF)
    __nv_bfloat16* hdst;  // SwiGLU's output (BF16)
    int64_t ld;
    int tokens, K, tok_tiles;
    float* amax;          // SwiGLU (optional): each token's largest |output|, raised with atomicMax (zeroed by the caller)
    // F32 SwiGLU (optional): the output quantized as quantize_static quantizes it, in place of dst: codes [tokens][cols / 2],
    // scales in token tiles, q_gs[t] = *q_g
    uint8_t* q_codes;
    uint8_t* q_scales;
    float* q_gs;
    const float* q_g;
    int q_cols;
};
static_assert(offsetof(Params, a_codes) % 64 == 0 && sizeof(TmaDesc) % 64 == 0, "descriptors sit on the map boundary");

struct alignas(128) Shared {
    alignas(128) uint8_t a_codes[kStages][kBT * 64];
    alignas(128) uint8_t b_codes[kStages][kBR * 64];
    alignas(16) uint32_t a_scale4[kScaleSlots][kBT * 4];
    alignas(16) uint8_t b_scales[kStages][2][kBR * kK64 * 4];
    alignas(8) uint64_t full[kStages];
    alignas(8) uint64_t empty[kStages];
    alignas(8) uint64_t tile_in;    // a BF16 output: the tile is the consumers' (an Add's residual is in it)
    alignas(8) uint64_t tile_out;   // a BF16 output: every consumer warp has written its part of the tile
    alignas(16) float gs[kBT];      // a BF16 output: the tile's token scales (zero past the call's tokens)
};
constexpr int kSmem = (int) sizeof(Shared);
static_assert(kSmem <= 99 * 1024, "one block's shared memory");
// A block's BF16 output tile takes the code stages' memory once the K loop is over: slabs of kSlabRows rows (128 bytes
// a token).
constexpr int kSlabRows = 64;
constexpr int kFetchStages = 12;   // stages before the K loop's end an Add asks for its residual lines
static_assert(offsetof(Shared, a_codes) == 0 && offsetof(Shared, b_codes) == sizeof(Shared::a_codes), "the code stages are one run");
static_assert(kBT * kBR * 2 <= (int) (sizeof(Shared::a_codes) + sizeof(Shared::b_codes)), "the output tile fits the code stages");
static_assert(kWarpRows == kSlabRows && kMmaRows == 8, "a warp's rows are one slab, its fragments the slab's 16-byte pieces");

template <int N, class F> __device__ __forceinline__ void with_live(int live, F&& f) {
    if (live >= N) f(std::integral_constant<int, N>{});
    else if constexpr (N > 1) with_live<N - 1>(live, f);
}

#include "fp4_dense_tile.cuh"

// ---------------------------------------------------------------------------------------- compute capability 8.9
// (Compute capability 8.6 runs the same kernel with each group's sum on the INT8 tensor cores: e2m1x4_operand, mma_group.)
// kernel_ada: kernel's product on the FP8 tensor cores, one 16-value scale group per instruction.  Every E2M1 code is an
// E4M3 value, so each warp turns both operands' codes into E4M3 bytes and runs mma m16n8k16 e4m3 from a zero
// accumulator for each group: a group's code products are multiples of 1/4 of at most 36, so its sum is exact in the
// MMA's accumulator.  That sum times the token's and the row's group scales is added into fp32 with one fma, group after
// group in K order, so a token's row keeps one order at any chunk length.  The block tile is 128 tokens x 256 weight
// rows (SwiGLU: 128 gate rows and the same 128 up rows), eight warps as 2 (tokens) x 4 (rows) of 64 x 64, K in stages of
// 64 values (four groups; four stages, filled by cp.async from every thread).  In step s of a stage thread (g, c) gives
// the MMA values 16s + 4c .. 16s + 4c + 3 of its rows, a 16-bit load of four codes; a row's two 16-byte halves are
// swapped in every other group of four rows, so the eight rows of a load fall in different banks.  At each stage's start
// a warp turns the group scales of its 64 tokens and 64 rows into fp32 in its own shared memory.  The epilogues are
// kernel's arithmetic, from the accumulators to global memory.
constexpr int kAdaBT = 128, kAdaBR = 256, kAdaStages = 4, kAdaThreads = 256;
constexpr int kAdaACodes = kAdaBT * 32, kAdaBCodes = kAdaBR * 32;               // a stage's 64 values: 32 code bytes a row
constexpr int kAdaAScales = kAdaBT * 4, kAdaBScales = kAdaBR * 4;               // and four scale bytes
constexpr int kAdaStage = kAdaACodes + kAdaBCodes + kAdaAScales + kAdaBScales;  // 13,824 bytes
constexpr int kAdaWarpScales = 2 * 4 * 64;   // a warp's group scales of a stage in fp32: its 64 tokens and 64 rows, 4 groups
constexpr int kAdaSmem = kAdaStages * kAdaStage + kAdaThreads / 32 * kAdaWarpScales * 4;

struct AdaParams {
    const uint8_t* a_codes;    // [tokens][K / 2]
    const uint8_t* a_scales;   // the scale tiles (act_bytes)
    const uint8_t* w[2];       // the plane matrices (SwiGLU: gate, up)
    const float* gs;
    const float* ws[2];        // the matrix scales
    float* dst;                // the plain product's output (FP32, or BF16 under BF)
    __nv_bfloat16* hdst;       // SwiGLU's output (BF16)
    float* amax;               // SwiGLU (optional)
    // F32 SwiGLU (optional): the output quantized as quantize_static quantizes it, in place of dst: codes [tokens][cols / 2],
    // scales in token tiles, q_gs[t] = *q_g
    uint8_t* q_codes;
    uint8_t* q_scales;
    float* q_gs;
    const float* q_g;
    int q_cols;
    int64_t ld, rows, K;
    int tokens, tok_tiles;
};

#ifdef FP4_ADA_PASS
__device__ __forceinline__ void cp_async16(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_addr(dst)), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src, int n) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(smem_addr(dst)), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned sel) {
    unsigned d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
// Compute capability 8.6 has no E4M3 tensor cores, so a group's sum runs on the INT8 ones.  The four E2M1 codes of the
// low 16 bits of w (the first value in the lowest nibble) become four int8 bytes of twice their value (0, 1, 2, 3, 4, 6,
// 8, 12 and their negatives): the magnitude from a table, and a negative code's byte negated.  0x80 - m is at least 0x74,
// so the subtraction borrows nothing from the next byte, and flipping bit 7 of it gives -m (0 stays 0).
__device__ __forceinline__ unsigned e2m1x4_operand(unsigned w) {
    const unsigned mag = prmt(0x03020100u, 0x0c080604u, w & 0x7777u);
    const unsigned negative = prmt(0u, 0xffffffffu, (w >> 1) & 0x4444u);   // 0xff in the byte of a code with its sign set
    const unsigned minus = (0x80808080u - mag) ^ 0x80808080u;
    return mag ^ ((mag ^ minus) & negative);
}
#else
// the four E2M1 codes of the low 16 bits of w (the first value in the lowest nibble) as four E4M3 bytes (exact): the
// magnitude from a table of the eight values' E4M3 codes, the sign moved from bit 3 of the nibble to bit 7 of the byte
__device__ __forceinline__ unsigned e2m1x4_operand(unsigned w) {
    const unsigned mag = prmt(0x3c383000u, 0x4c484440u, w & 0x7777u);
    const unsigned sign = prmt(0u, 0x80808080u, (w >> 1) & 0x4444u);
    return mag | sign;
}
#endif
// two UE4M3 scale bytes (the low 16 bits of v) as floats (exact), the low byte in x
__device__ __forceinline__ float2 ue4m3x2_float2(unsigned v) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) v, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
// d = A (16 tokens x 16 values) * B (16 values x 8 weight rows) of a scale group, from a zero accumulator.  8.6: the int8
// operands hold twice each code, so the s32 sums are four times the group's (at most 4 * 576, exact) and a quarter of
// each as fp32 is the number the E4M3 tensor cores give on 8.9: every later operation has the same bits there and here.
__device__ __forceinline__ void mma_group(float* d, unsigned a0, unsigned a1, unsigned b) {
    int s[4];
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(s[0]), "=r"(s[1]), "=r"(s[2]), "=r"(s[3])
                 : "r"(a0), "r"(a1), "r"(b), "r"(0));
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = (float) s[i] * 0.25f;
}
#else
// d = A (16 tokens x 16 values, E4M3) * B (16 values x 8 weight rows, E4M3) of a scale group, from a zero accumulator
__device__ __forceinline__ void mma_group(float* d, unsigned a0, unsigned a1, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b), "f"(0.0f));
}
#endif
#endif

// the block's row of the warp's 8-row fragment f (SwiGLU: gate fragments 0..3, the same rows' up fragments 4..7)
template <bool SWIGLU> __device__ __forceinline__ int ada_row(int wrw, int f) {
    if constexpr (SWIGLU) return f < 4 ? 32 * wrw + 8 * f : kAdaBR / 2 + 32 * wrw + 8 * (f - 4);
    else return 64 * wrw + 8 * f;
}
// E2M1 to nearest, ties to the even code, saturating (defined below): the rounding of cvt.rn.satfinite.e2m1x2.f32,
// which 8.9 lacks
__device__ __forceinline__ unsigned e2m1_rn(float x);

template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
__global__ __launch_bounds__(kAdaThreads, 1) void kernel_ada(const __grid_constant__ AdaParams p) {
#ifndef FP4_ADA_PASS
    __trap();   // 9.0 and up run kernel
#else
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr int loaded = SWIGLU ? kAdaBR / 2 : kAdaBR;   // the rows a block reads of each matrix
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
    const int wtk = warp >> 2, wrw = warp & 3;
    const int tok_tile = (int) blockIdx.x % p.tok_tiles;
    const int64_t row_begin = (int64_t) ((int) blockIdx.x / p.tok_tiles) * loaded;
    const int token_begin = tok_tile * kAdaBT;
    const int64_t K = p.K, half = K / 2;
    const int ktiles = (int) (K / 64);
    const size_t scale_off = (size_t) p.rows * (size_t) half;   // nvfp4p::scale_offset
    // stage st <- K tile kt (values 64 kt ..): codes and scales, zeros past the tokens and the rows; a row's 16-byte
    // halves (groups 0, 1 and 2, 3) trade places when bit 2 of the row is set
    const auto load = [&](int kt, int st) {
        unsigned char* ac = smem + st * kAdaStage;
        unsigned char* bc = ac + kAdaACodes;
        unsigned char* asc = bc + kAdaBCodes;
        unsigned char* bsc = asc + kAdaAScales;
        {
            const int r = tid >> 1, pc = tid & 1, t = token_begin + r;
            const bool ok = t < p.tokens;
            const uint8_t* src = p.a_codes + (int64_t) (ok ? t : 0) * half + kt * 32 + pc * 16;
            cp_async16(ac + r * 32 + (pc ^ ((r >> 2) & 1)) * 16, src, ok ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * kAdaThreads, r = idx >> 1, pc = idx & 1;
            const int m = SWIGLU ? r / loaded : 0;
            const int64_t wr = row_begin + (SWIGLU ? r % loaded : r);
            const bool ok = wr < p.rows;
            const uint8_t* src = p.w[m] + (ok ? wr : 0) * half + kt * 32 + pc * 16;
            cp_async16(bc + r * 32 + (pc ^ ((r >> 2) & 1)) * 16, src, ok ? 16 : 0);
        }
        if (tid < kAdaBT) {   // a token's four groups: scale tile (t / 256) * (K / 256) + kt / 4, row t % 256
            const int t = token_begin + tid;
            const bool ok = t < p.tokens;
            const int64_t tt = ok ? t : 0;
            const uint8_t* src = p.a_scales + ((tt / kBT) * (K / 256) + kt / 4) * kScaleTileBytes + (tt % kBT) * 16 + (kt % 4) * 4;
            cp_async4(asc + tid * 4, src, ok ? 4 : 0);
        }
        {   // a row's four groups: nvfp4p::scale_index(row, 4 kt .. 4 kt + 3, K)
            const int r = tid;
            const int m = SWIGLU ? r / loaded : 0;
            const int64_t wr = row_begin + (SWIGLU ? r % loaded : r);
            const bool ok = wr < p.rows;
            const int64_t rr = ok ? wr : 0;
            const uint8_t* src = p.w[m] + scale_off + ((rr / 128) * (K / 64) + kt) * 512 + (rr & 31) * 16 + ((rr & 127) >> 5) * 4;
            cp_async4(bsc + r * 4, src, ok ? 4 : 0);
        }
    };
    float acc[4][8][4] = {};
    // the warp's group scales of the stage in fp32: tokens as [group][g][mt][h] (token 16 mt + 8 h + g of its 64), rows
    // as [group][c][f][e] (row 2c + e of fragment f), so a step's scales of a thread are 8 and 16 consecutive floats
    float* const tsc = reinterpret_cast<float*>(smem + kAdaStages * kAdaStage) + warp * kAdaWarpScales;
    float* const rsc = tsc + kAdaWarpScales / 2;
    const int half_swap = (g >> 2) & 1;   // the thread's rows (g mod 8) have their 16-byte halves swapped
#pragma unroll
    for (int st = 0; st < kAdaStages - 1; ++st) {
        if (st < ktiles) load(st, st);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
#pragma unroll 1
    for (int kt = 0; kt < ktiles; ++kt) {
        asm volatile("cp.async.wait_group %0;" ::"n"(kAdaStages - 2) : "memory");
        __syncthreads();   // stage kt is in, and every warp has left stage kt - 1, which the next load refills
        if (kt + kAdaStages - 1 < ktiles) load(kt + kAdaStages - 1, (kt + kAdaStages - 1) % kAdaStages);
        asm volatile("cp.async.commit_group;" ::: "memory");
        const unsigned char* ac = smem + (kt % kAdaStages) * kAdaStage;
        const unsigned char* bc = ac + kAdaACodes;
        const unsigned char* asc = bc + kAdaBCodes;
        const unsigned char* bsc = asc + kAdaAScales;
        {   // lane l converts the four group scales of the warp's tokens 2l, 2l + 1 and of its rows 2l, 2l + 1
            const int r = 2 * lane;
            const uint2 tb = *reinterpret_cast<const uint2*>(asc + (wtk * 64 + r) * 4);
            const uint2 rb = *reinterpret_cast<const uint2*>(bsc + (ada_row<SWIGLU>(wrw, r >> 3) + (r & 7)) * 4);
            const int tg = r & 7, tmt = r >> 4, th = (r >> 3) & 1, rf = r >> 3, rc = (r & 7) >> 1;
            __syncwarp();   // every lane is done with the last stage's scales
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const unsigned sel = (unsigned) q | (unsigned) (4 + q) << 4;   // byte q of each of the two rows
                const float2 t = ue4m3x2_float2(prmt(tb.x, tb.y, sel));
                tsc[((q * 8 + tg) * 4 + tmt) * 2 + th] = t.x;
                tsc[((q * 8 + tg + 1) * 4 + tmt) * 2 + th] = t.y;
                *reinterpret_cast<float2*>(rsc + ((q * 4 + rc) * 8 + rf) * 2) = ue4m3x2_float2(prmt(rb.x, rb.y, sel));
            }
            __syncwarp();
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {   // group s: the thread's codes 4c .. 4c + 3 of it, from each of its rows
            const int off = (((s >> 1) ^ half_swap) << 4) + ((s & 1) << 3) + 2 * c;
            const auto codes = [&](const unsigned char* tile, int row) {
                return e2m1x4_operand(*reinterpret_cast<const unsigned short*>(tile + row * 32 + off));
            };
            unsigned a[4][2], b[8];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int h = 0; h < 2; ++h) a[mt][h] = codes(ac, wtk * 64 + mt * 16 + g + 8 * h);
#pragma unroll
            for (int f = 0; f < 8; ++f) b[f] = codes(bc, ada_row<SWIGLU>(wrw, f) + g);
            float ts[8], rs[16];   // the step's scales of tokens (mt, h) and of rows (f, e)
#pragma unroll
            for (int i = 0; i < 2; ++i)
                *reinterpret_cast<float4*>(ts + 4 * i) = *reinterpret_cast<const float4*>(tsc + (s * 8 + g) * 8 + 4 * i);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                *reinterpret_cast<float4*>(rs + 4 * i) = *reinterpret_cast<const float4*>(rsc + (s * 4 + c) * 16 + 4 * i);
#pragma unroll
            for (int f = 0; f < 8; ++f)
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    float d[4];
                    mma_group(d, a[mt][0], a[mt][1], b[f]);
                    acc[mt][f][0] = fmaf(d[0], ts[2 * mt] * rs[2 * f], acc[mt][f][0]);
                    acc[mt][f][1] = fmaf(d[1], ts[2 * mt] * rs[2 * f + 1], acc[mt][f][1]);
                    acc[mt][f][2] = fmaf(d[2], ts[2 * mt + 1] * rs[2 * f], acc[mt][f][2]);
                    acc[mt][f][3] = fmaf(d[3], ts[2 * mt + 1] * rs[2 * f + 1], acc[mt][f][3]);
                }
        }
    }
    // kernel's epilogue arithmetic: thread (g, c) holds tokens g and g + 8 of each 16-token fragment, rows 2c and 2c + 1
    // of each 8-row fragment; the scale a rounded multiply, the add after it a separate rounded add
    const float s0 = *p.ws[0];
    const float s1 = SWIGLU ? *p.ws[1] : 0.0f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = token_begin + wtk * 64 + mt * 16 + g + 8 * h;
            const bool live = t < p.tokens;
            const float gt = live ? p.gs[t] : 0.0f;
            if constexpr (SWIGLU) {
                const float ag = __fmul_rn(gt, s0), au = __fmul_rn(gt, s1);
                if constexpr (F32) {
                    // kernel's F32 SwiGLU epilogue: FP32 rows, or quantize_static's codes, scales and token scales
                    float v[4][2];
#pragma unroll
                    for (int f = 0; f < 4; ++f)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float gg = __fmul_rn(acc[mt][f][2 * h + e], ag);
                            const float uu = __fmul_rn(acc[mt][f + 4][2 * h + e], au);
                            v[f][e] = live ? __fmul_rn(kernels::silu_quotient(gg), uu) : 0.0f;   // (a dead fragment's sums are not set)
                        }
                    if (!p.q_codes) {
                        if (!live) continue;
#pragma unroll
                        for (int f = 0; f < 4; ++f)
                            *reinterpret_cast<float2*>(p.dst + (int64_t) t * p.ld + row_begin + 32 * wrw + 8 * f + 2 * c) =
                                make_float2(v[f][0], v[f][1]);
                        continue;
                    }
                    // quantize_static's arithmetic on the warp's two groups of 16 outputs (fragments 0-1 and 2-3)
                    const float qg = *p.q_g, raw_inv_g = qg > 0.0f ? 1.0f / qg : 0.0f, inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
#pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
                        float m = 0.0f;
#pragma unroll
                        for (int f = 2 * grp; f < 2 * grp + 2; ++f) m = fmaxf(m, fmaxf(fabsf(v[f][0]), fabsf(v[f][1])));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                        const float sd_g = sd * qg;
                        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
                        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                        uint32_t w[2];
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int f = 2 * grp + k;
                            // the low nibble is the even row, the high nibble the odd one
                            const unsigned short cbyte = (unsigned short) (e2m1_rn(v[f][0] * inv) | (e2m1_rn(v[f][1] * inv) << 4));
                            w[k] = (uint32_t) (cbyte & 0xff) << (8 * c);
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 1);
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 2);
                        }
                        const int b = (row_begin + 32 * wrw) / 16 + grp;   // the group's index in the row
                        if (c == grp) {
                            if (live) *reinterpret_cast<uint2*>(p.q_codes + (int64_t) t * (p.q_cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
                            p.q_scales[((int64_t) (t / kBT) * (p.q_cols / 256) + b / 16) * kScaleTileBytes + (t % kBT) * 16 + (b & 15)] =
                                (uint8_t) sb;
                        }
                    }
                    if (live && row_begin == 0 && wrw == 0 && c == 0) p.q_gs[t] = qg;
                    continue;
                }
                float m = 0.0f;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    float v[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gg = __fmul_rn(acc[mt][f][2 * h + e], ag);
                        const float uu = __fmul_rn(acc[mt][f + 4][2 * h + e], au);
                        v[e] = __fmul_rn(kernels::silu_quotient(gg), uu);
                    }
                    const __nv_bfloat162 hv = __floats2bfloat162_rn(v[0], v[1]);   // the amax is of the stored values
                    m = fmaxf(m, fmaxf(fabsf(__low2float(hv)), fabsf(__high2float(hv))));
                    if (live) *reinterpret_cast<__nv_bfloat162*>(p.hdst + (int64_t) t * p.ld + row_begin + 32 * wrw + 8 * f + 2 * c) = hv;
                }
                if (p.amax) {   // the token's largest |value|: its four lanes, then one atomic (max is exact)
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                    if (c == 0 && live) atomicMax(reinterpret_cast<int*>(p.amax + t), __float_as_int(m));
                }
            } else {
                if (!live) continue;
                const float alpha = __fmul_rn(gt, s0);
                float2 res[8];   // ADD: every residual pair loaded before any is written back
#pragma unroll
                for (int f = 0; f < 8; ++f) {
                    const int64_t r = row_begin + 64 * wrw + 8 * f + 2 * c;
                    res[f] = make_float2(0.0f, 0.0f);
                    if (ADD && r < p.rows) {
                        if constexpr (BF)
                            res[f] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                                reinterpret_cast<const __nv_bfloat16*>(p.dst) + (int64_t) t * p.ld + r));
                        else
                            res[f] = __ldcg(reinterpret_cast<const float2*>(p.dst + (int64_t) t * p.ld + r));
                    }
                }
#pragma unroll
                for (int f = 0; f < 8; ++f) {
                    const int64_t r = row_begin + 64 * wrw + 8 * f + 2 * c;
                    if (r >= p.rows) continue;
                    float2 v = make_float2(__fmul_rn(acc[mt][f][2 * h], alpha), __fmul_rn(acc[mt][f][2 * h + 1], alpha));
                    if constexpr (ADD) v = make_float2(__fadd_rn(res[f].x, v.x), __fadd_rn(res[f].y, v.y));
                    if constexpr (BF)
                        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(p.dst) + (int64_t) t * p.ld + r) =
                            __floats2bfloat162_rn(v.x, v.y);
                    else
                        *reinterpret_cast<float2*>(p.dst + (int64_t) t * p.ld + r) = v;
                }
            }
        }
    if constexpr (SWIGLU && F32) {
        // quantize_static's padding rows of the last 256-token scale tile: zero the scales of the tokens past the call
        if (p.q_codes && blockIdx.x == 0) {
            const int tok_end = p.tok_tiles * kAdaBT;
            const int padded_tokens = (p.tokens + kBT - 1) / kBT * kBT;
            const int total_b = p.q_cols / 16, tiles_b = p.q_cols / 256;
            for (int idx = tid; idx < (padded_tokens - tok_end) * total_b; idx += kAdaThreads) {
                const int t = tok_end + idx / total_b, b = idx % total_b;
                p.q_scales[((int64_t) (t / kBT) * tiles_b + b / 16) * kScaleTileBytes + (t % kBT) * 16 + (b & 15)] = 0;
            }
        }
    }
#endif
}

// E2M1 to nearest, ties to the even code, saturating: the rounding of cvt.rn.satfinite.e2m1x2.f32, which 8.9 lacks
// (nvfp4_planes.cu rounds the same way)
__device__ __forceinline__ unsigned e2m1_rn(float x) {
    const float a = fabsf(x);
    const unsigned c = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.0f ? 6 : 7;
    return c | ((__float_as_uint(x) >> 31) << 3);   // the sign bit is the value's, a negative zero's too
}

// A supplied row maximum makes all 16-value groups independent. The other paths
// compute row reductions in one warp.
constexpr int kAmaxThreads = 128;

// Token scale g = amax / (6 * 448); per 16 values
// a UE4M3 scale of block amax / (6 g); codes round to nearest even on x / (scale * g), value 2b in byte b's low nibble.
// NORM: the row is RMSNorm'd first (x * rsqrt(mean(x^2) + eps) * nw), the normed row optionally written to xn (Xn: FP32,
// or rounded to BF16).
// AMAX: each row's largest |value| is given (rowmax), so the row is read once.  In: float or __nv_bfloat16 rows.
// fixed_g: one calibrated scale for every token (a checkpoint's static input_scale) in place of amax / (6 * 448); a
// value past 6 * 448 * g saturates.
template <bool NORM, bool AMAX = false, class In = float, class Xn = float>
__global__ void quantize_kernel(const In* __restrict__ x, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                float* __restrict__ gs, int cols, int64_t ld, int64_t rows, const float* __restrict__ nw = nullptr,
                                float eps = 0.0f, Xn* __restrict__ xn = nullptr, const float* __restrict__ rowmax = nullptr,
                                const float* __restrict__ fixed_g = nullptr) {
    constexpr int threads = AMAX ? kAmaxThreads : 32;
    const int lane = threadIdx.x % threads;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x / threads) + threadIdx.x / threads;
    const int nb = cols / 16, ktiles = cols / 256;
    const int64_t tile_base = (r / kBT) * ktiles;
    uint8_t* srow = scales + (r % kBT) * 16;
    if (r >= rows) {   // padding of the last token tile: its scales are defined (zero), no codes are read
        for (int kt = lane; kt < ktiles; kt += threads) *reinterpret_cast<uint4*>(srow + (tile_base + kt) * kScaleTileBytes) = make_uint4(0, 0, 0, 0);
        return;
    }
    const In* xr = x + r * ld;
    float inv_rms = 1.0f;
    if (NORM) {
        float ss = 0.0f;
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v;
                if constexpr (std::is_same_v<In, float>) {
                    v = *(const float4*) (xr + 16 * b + 4 * i);
                } else {
                    const uint2 u = *(const uint2*) (xr + 16 * b + 4 * i);
                    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                    const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                    v = make_float4(a.x, a.y, c.x, c.y);
                }
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        inv_rms = rsqrtf(ss / (float) cols + eps);
    }
    // value c of the row as the quantizer sees it
    auto val4 = [&](int c) -> float4 {
        float4 v;
        if constexpr (std::is_same_v<In, float>) {
            v = *(const float4*) (xr + c);
        } else {
            const uint2 u = *(const uint2*) (xr + c);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            v = make_float4(a.x, a.y, b.x, b.y);
        }
        if (NORM) {
            const float4 w = *(const float4*) (nw + c);
            v = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y, v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
        return v;
    };
    float amax = 0.0f;
    if (AMAX) {
        amax = rowmax[r];
    } else if (!fixed_g || (NORM && xn)) {
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = val4(16 * b + 4 * i);
                if (NORM && xn) {
                    if constexpr (std::is_same_v<Xn, float>) {
                        *(float4*) (xn + r * cols + 16 * b + 4 * i) = v;
                    } else {
                        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
                        const __nv_bfloat162 c = __floats2bfloat162_rn(v.z, v.w);
                        *reinterpret_cast<uint2*>(xn + r * cols + 16 * b + 4 * i) =
                            make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&c));
                    }
                }
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    const float g = fixed_g ? *fixed_g : amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[r] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    for (int b = lane; b < nb; b += threads) {
        float v[16];
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 t = val4(16 * b + 4 * i);
            v[4 * i] = t.x; v[4 * i + 1] = t.y; v[4 * i + 2] = t.z; v[4 * i + 3] = t.w;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
        }
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short c;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
            c = (unsigned short) (e2m1_rn(v[2 * j] * inv) | (e2m1_rn(v[2 * j + 1] * inv) << 4));
#else
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                : "=h"(c) : "f"(v[2 * j] * inv), "f"(v[2 * j + 1] * inv));   // the first source is the high nibble
#endif
            w[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
        }
        *reinterpret_cast<uint2*>(codes + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
        srow[(tile_base + b / 16) * kScaleTileBytes + (b & 15)] = (uint8_t) sb;
    }
}

// ----------------------------------------------------------------------------------------------------- host

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

// A byte matrix [rows][cols] (row stride `stride` bytes), box [box_r][box_c], into a kernel argument.
TmaDesc map_2d(const void* base, uint64_t cols, uint64_t rows, uint64_t stride, uint32_t box_c, uint32_t box_r,
               CUtensorMapSwizzle swizzle, CUtensorMapL2promotion promo, const char* what,
               CUtensorMapDataType type = CU_TENSOR_MAP_DATA_TYPE_UINT8) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) {
        basalt::log::error("basalt", "fp4 dense: cuTensorMapEncodeTiled is unavailable");
        std::exit(1);
    }
    CUtensorMap m;
    const cuuint64_t dim[2] = {cols, rows}, str[1] = {stride};
    const cuuint32_t box[2] = {box_c, box_r}, es[2] = {1, 1};
    if (f(&m, type, 2, const_cast<void*>(base), dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
          swizzle, promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "fp4 dense: tensor map of %s failed", what);
        std::exit(1);
    }
    TmaDesc d;
    std::memcpy(&d, &m, sizeof d);
    return d;
}

int64_t padded(int64_t tokens) { return (tokens + kBT - 1) / kBT * kBT; }

// The blocks of a quantizer that reads a row once per reduction (its RMS, its largest value) and once more for its codes.
// When the chunk outgrows a small L2 and all its rows are in flight, the rereads go to memory again: there, smaller blocks
// that ask for unused shared memory bound the blocks resident on an SM, and so the rows in flight, until a reread hits.
struct RereadShape {
    unsigned grid, threads;
    size_t smem;
};
RereadShape reread_shape(int64_t rows, int64_t cols) {
#if BASALT_CUDA_CC == 121
    constexpr int64_t kL2Bytes = 20 << 20;
    if (rows * cols * (int64_t) sizeof(float) > kL2Bytes)
        return {(unsigned) (padded(rows) / 2), 64, 48 << 10};   // the most shared memory a kernel gets without an attribute
#endif
    return {(unsigned) (padded(rows) / 8), 256, 0};
}

// the current device has TMA and the FP4 tensor cores (compute capability 9.0 and up: the build's 12.0), per device
bool tma_device() {
    static std::atomic<signed char> known[64];   // per device: 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return true; }
    signed char k = known[dev].load(std::memory_order_acquire);
    if (k == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return true;
        }
        k = major >= 9 ? 2 : 1;
        known[dev].store(k, std::memory_order_release);
    }
    return k == 2;
}

template <bool SWIGLU, bool ADD, bool BF, bool F32>
void launch_ada(const Params& q, const void* w0, const void* w1, int64_t rows, int64_t K, const void* act, int64_t tokens,
                cudaStream_t s) {
    constexpr int loaded = SWIGLU ? kAdaBR / 2 : kAdaBR;
    static std::atomic<bool> configured[64];   // the shared-memory opt-in is per device and per kernel
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(kernel_ada<SWIGLU, ADD, BF, F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, kAdaSmem), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    AdaParams p{};
    p.a_codes = (const uint8_t*) act;
    p.a_scales = (const uint8_t*) act + tokens * (K / 2);
    p.w[0] = (const uint8_t*) w0;
    p.w[1] = (const uint8_t*) (SWIGLU ? w1 : w0);
    p.gs = q.gs;
    p.ws[0] = q.ws[0];
    p.ws[1] = q.ws[1];
    p.dst = q.dst;
    p.hdst = q.hdst;
    p.amax = q.amax;
    p.q_codes = q.q_codes;
    p.q_scales = q.q_scales;
    p.q_gs = q.q_gs;
    p.q_g = q.q_g;
    p.q_cols = q.q_cols;
    p.ld = q.ld;
    p.rows = rows;
    p.K = K;
    p.tokens = (int) tokens;
    p.tok_tiles = (int) ((tokens + kAdaBT - 1) / kAdaBT);
    const int64_t row_tiles = (rows + loaded - 1) / loaded;
    kernel_ada<SWIGLU, ADD, BF, F32><<<(unsigned) (row_tiles * p.tok_tiles), kAdaThreads, kAdaSmem, s>>>(p);
    ck(cudaGetLastError(), "product (8.9)");
}


template <int BT, bool SWIGLU, bool ADD, bool BF, bool F32>
void launch_tile(Params p, const void* w0, const void* w1, int64_t rows, int64_t K, const void* act, int64_t tokens, cudaStream_t s) {
    constexpr int loaded_rows = kBR / (SWIGLU ? 2 : 1);
    static std::atomic<bool> configured[64];   // the shared-memory opt-in is per device and per kernel
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(kernel<BT, SWIGLU, ADD, BF, F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    const uint8_t* a = (const uint8_t*) act;
    const int64_t code_bytes = tokens * (K / 2);
    p.a_codes = map_2d(a, K / 2, tokens, K / 2, 64, BT, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE, "activation codes");
    p.a_scales = map_2d(a + code_bytes, 256, padded(tokens) / kBT * (K / 256) * 16, 256, 256, BT / 16,
                        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, "activation scales");
    const void* w[2] = {w0, w1};
    for (int b = 0; b < (SWIGLU ? 2 : 1); ++b) {
        const uint8_t* wb = (const uint8_t*) w[b];
        p.b_codes[b] = map_2d(wb, K / 2, rows, K / 2, 64, loaded_rows, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, "weight codes");
        p.b_scales[b] = map_2d(wb + rows * K / 2, 16, (uint64_t) rows * K / 256, 16, 16, 64, CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_NONE, "weight scales");
    }
    if constexpr ((SWIGLU && !F32) || BF) {   // the BF16 rows a block's tile is stored to (and, for the add, loaded from)
        const void* out = SWIGLU ? (const void*) p.hdst : (const void*) p.dst;
        p.out = map_2d(out, (uint64_t) rows, (uint64_t) tokens, (uint64_t) p.ld * 2, kSlabRows, BT, CU_TENSOR_MAP_SWIZZLE_128B,
                       CU_TENSOR_MAP_L2_PROMOTION_NONE, "output rows", CU_TENSOR_MAP_DATA_TYPE_UINT16);
    }
    p.K = (int) K;
    p.tokens = (int) tokens;
    p.tok_tiles = (int) ((tokens + kBT - 1) / kBT);
    const int64_t row_tiles = rows / loaded_rows;
    kernel<BT, SWIGLU, ADD, BF, F32><<<(unsigned) (row_tiles * p.tok_tiles), kThreads, kSmem, s>>>(p);
    ck(cudaGetLastError(), "product");
}

template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
void launch(Params p, const void* w0, const void* w1, int64_t rows, int64_t K, const void* act, int64_t tokens, cudaStream_t s) {
    if (!tma_device()) {
        launch_ada<SWIGLU, ADD, BF, F32>(p, w0, w1, rows, K, act, tokens, s);
        return;
    }
    // A short prompt needlessly moves at least half a tile of padding. Only shrink a single
    // block's token dimension, so the scale layout, row offsets and K reduction stay fixed.
#if BASALT_CUDA_CC == 121
    if (tokens <= kBT / 2)
        return launch_tile<kBT / 2, SWIGLU, ADD, BF, F32>(p, w0, w1, rows, K, act, tokens, s);
#endif
    launch_tile<kBT, SWIGLU, ADD, BF, F32>(p, w0, w1, rows, K, act, tokens, s);
}

// `bf16`: the output rows are BF16, written by tensor stores (16-byte aligned, a multiple of 16 bytes apart).
void check(const void* a, const void* b, int64_t rows, int64_t K, int64_t tokens, const void* act, const void* dst, int64_t ld,
           const char* what, bool bf16 = false, const float* gs = nullptr) {
    const auto al = [](const void* v, size_t n) { return (reinterpret_cast<uintptr_t>(v) & (n - 1)) == 0; };
    if (rows <= 0 || rows % 128 || K <= 0 || K % 256 || tokens <= 0 || ld < rows || (ld & (bf16 ? 7 : 1)) || !al(a, 16) || !al(b, 16) ||
        !al(act, 16) || !al(dst, bf16 ? 16 : 8) || (bf16 && !al(gs, 16))) {
        basalt::log::error("basalt", "fp4 dense: %s: rows %lld K %lld tokens %lld ld %lld", what, (long long) rows, (long long) K,
                           (long long) tokens, (long long) ld);
        std::exit(1);
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (cols / 2) + (size_t) padded(rows) * (size_t) (cols / 16);
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const int threads_1p = (int) (cols / 16);
    if (threads_1p >= 128 && threads_1p <= 768 && (threads_1p & 31) == 0) {
        detail::launch_quantize_1pass(x, codes, scales, gs, rows, cols, ld, stream);
    } else {
        const RereadShape b = reread_shape(rows, cols);
        quantize_kernel<false><<<b.grid, b.threads, b.smem, (cudaStream_t) stream>>>(
            x, codes, scales, gs, (int) cols, ld, rows);
        ck(cudaGetLastError(), "quantize");
    }
}

void quantize_static(const float* x, int64_t rows, int64_t cols, int64_t ld, const float* input_scale, void* act, float* gs,
                     void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize_static %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(x, codes, scales, gs, (int) cols, ld, rows, nullptr, 0.0f,
                                                                    (float*) nullptr, nullptr, input_scale);
    ck(cudaGetLastError(), "quantize_static");
}

void rms_norm_quantize_static(const float* x, const float* w, float eps, int64_t rows, int64_t cols, const float* input_scale,
                              void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize_static %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const RereadShape b = reread_shape(rows, cols);
    quantize_kernel<true><<<b.grid, b.threads, b.smem, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, cols, rows, w, eps, (float*) nullptr, nullptr, input_scale);
    ck(cudaGetLastError(), "rms_norm_quantize_static");
}

void quantize_amax(const uint16_t* x, const float* rowmax, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs,
                   void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    constexpr int per_block = 256 / kAmaxThreads;
    const unsigned grid = (unsigned) ((padded(rows) + per_block - 1) / per_block);
    quantize_kernel<false, true, __nv_bfloat16><<<grid, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), codes, scales, gs, (int) cols, ld, rows, nullptr, 0.0f,
                                                                          static_cast<float*>(nullptr), rowmax);
    ck(cudaGetLastError(), "quantize_amax");
}

void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs, float* xn,
                       void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const RereadShape b = reread_shape(rows, cols);
    quantize_kernel<true><<<b.grid, b.threads, b.smem, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, cols, rows, w, eps, xn);
    ck(cudaGetLastError(), "rms_norm_quantize");
}

void product(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs, int64_t tokens,
             float* dst, int64_t ld, bool add, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product");
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = dst;
    p.ld = ld;
    if (add) launch<false, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
    else launch<false, false>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void product_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                  int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product_bf16", true, gs);
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = reinterpret_cast<float*>(dst);
    p.ld = ld;
    launch<false, false, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void product_add_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                      int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product_add_bf16", true, gs);
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = reinterpret_cast<float*>(dst);
    p.ld = ld;
    launch<false, true, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void rms_norm_quantize(const uint16_t* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs,
                       uint16_t* xn, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15) ||
        (xn && (reinterpret_cast<uintptr_t>(xn) & 15))) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<true, false, __nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), codes, scales, gs, (int) cols, cols, rows, w, eps,
        reinterpret_cast<__nv_bfloat16*>(xn));
    ck(cudaGetLastError(), "rms_norm_quantize");
}

void swiglu(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
            const void* act, const float* gs, int64_t tokens, uint16_t* dst, int64_t ld, void* stream, float* amax) {
    check(w_gate, w_up, rows, K, tokens, act, dst, ld, "swiglu", true, gs);
    Params p{};
    p.amax = amax;
    if (amax && cudaMemsetAsync(amax, 0, (size_t) tokens * sizeof(float), (cudaStream_t) stream) != cudaSuccess)
        ck(cudaGetLastError(), "swiglu amax");
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.hdst = reinterpret_cast<__nv_bfloat16*>(dst);
    p.ld = ld;
    launch<true, false>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

void swiglu_f32(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
                const void* act, const float* gs, int64_t tokens, float* dst, int64_t ld, void* stream) {
    check(w_gate, w_up, rows, K, tokens, act, dst, ld, "swiglu_f32");
    Params p{};
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.dst = dst;
    p.ld = ld;
    launch<true, false, false, true>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

void swiglu_quantize_static(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows,
                            int64_t K, const void* act, const float* gs, int64_t tokens, const float* input_scale, void* out,
                            float* out_gs, void* stream) {
    check(w_gate, w_up, rows, K, tokens, act, out, rows, "swiglu_quantize_static");
    if (rows % 256 || out == act || out_gs == gs) {
        basalt::log::error("basalt", "fp4 dense: swiglu_quantize_static: %lld rows, or its output over its input", (long long) rows);
        std::exit(1);
    }
    Params p{};
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.q_codes = (uint8_t*) out;
    p.q_scales = p.q_codes + (size_t) tokens * (size_t) (rows / 2);
    p.q_gs = out_gs;
    p.q_g = input_scale;
    p.q_cols = (int) rows;
    launch<true, false, false, true>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

}  // namespace basalt::prefill::fp4_dense
