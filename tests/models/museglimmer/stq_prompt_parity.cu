// tests/models/museglimmer/stq_prompt_parity.cu - GPU parity, chunk/row invariance gate, and microbenchmark for
// Muse Glimmer's dense STQ-Trellis (PAIR1) prompt kernels:
//   - all 21 even rates n = 24..64 against double-precision CPU reference
//   - all 5 Muse Glimmer geometries at n = 40, 48, 56, 64
//   - blocking row-invariance & chunk-split gate: exact 32-bit identity across M = 1..2048
//     and across 2048 vs (500 + 1548) chunk splits
//   - fused stripped gate+up+SwiGLU+down prompt MLP parity and M-invariance
//   - W18 (18-bit codeword window, rates 44..64): prompt GEMM in all three modes and a W16/W18 dual MLP
//   - untied mixed-rate gate/up MLP and a small-pool run
//   - optional --bench microbenchmark (TFLOP/s)
#include "basalt/core/pinned.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/stq_dense.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace sk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int kStripReadTokens = 832;

float portable_random(std::mt19937& rng, int low, int high, int denominator) {
    return (float) (low + (int) (rng() % (uint32_t) (high - low + 1))) / (float) denominator;
}

uint16_t random_f16_scale(std::mt19937& rng) {
    const float magnitude = portable_random(rng, 256, 1536, 1024);
    return basalt::kernels::f16_from_f32(rng() & 1 ? magnitude : -magnitude);
}

struct HostStqMat {
    std::vector<uint8_t> trellis;
    std::vector<uint16_t> suh, svh;
    int64_t rows = 0, K = 0;
    int rate_n = 0;
    int window = 16;
    uint8_t* d_trellis = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr;

    void fill_random(int64_t r, int64_t k, int n, uint32_t seed, int win = 16) {
        rows = r;
        K = k;
        rate_n = n;
        window = win;
        std::mt19937 rng(seed);
        const size_t tbytes = (size_t) rows * (size_t) K * (size_t) rate_n / 128u;
        trellis.resize(tbytes);
        for (size_t i = 0; i < tbytes; i += 4) {
            const uint32_t v = rng();
            std::memcpy(trellis.data() + i, &v, std::min<size_t>(4, tbytes - i));
        }
        suh.resize((size_t) K);
        svh.resize((size_t) rows);
        for (uint16_t& scale : suh) scale = random_f16_scale(rng);
        for (uint16_t& scale : svh) scale = random_f16_scale(rng);
    }

    void zero_first_rows(int64_t n) {
        const size_t row_bytes = trellis.size() / (size_t) rows;
        std::fill_n(trellis.begin(), row_bytes * (size_t) n, (uint8_t) 0);
    }

    void upload() {
        need_cuda(cudaMalloc(&d_trellis, trellis.size()), "malloc trellis");
        need_cuda(cudaMalloc(&d_suh, suh.size() * 2), "malloc suh");
        need_cuda(cudaMalloc(&d_svh, svh.size() * 2), "malloc svh");
        need_cuda(cudaMemcpy(d_trellis, trellis.data(), trellis.size(), cudaMemcpyHostToDevice), "copy trellis");
        need_cuda(cudaMemcpy(d_suh, suh.data(), suh.size() * 2, cudaMemcpyHostToDevice), "copy suh");
        need_cuda(cudaMemcpy(d_svh, svh.data(), svh.size() * 2, cudaMemcpyHostToDevice), "copy svh");
    }

    sk::StqDenseMat dev() const { return {d_trellis, d_suh, d_svh, rows, K, rate_n, window}; }

    ~HostStqMat() {
        if (d_trellis) cudaFree(d_trellis);
        if (d_suh) cudaFree(d_suh);
        if (d_svh) cudaFree(d_svh);
    }
};

double agg_rel_err(const float* got, const float* ref, size_t n) {
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) got[i] - (double) ref[i];
        e2 += d * d;
        r2 += (double) ref[i] * (double) ref[i];
    }
    return r2 > 0.0 ? std::sqrt(e2 / r2) : 0.0;
}

std::vector<float> make_inputs(int M, int64_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) M * (size_t) K);
    for (float& v : x) v = nd(rng);
    return x;
}

std::vector<float> download(const float* d_y, size_t n, cudaStream_t st) {
    std::vector<float> y(n);
    need_cuda(cudaStreamSynchronize(st), "sync download");
    need_cuda(cudaMemcpy(y.data(), d_y, n * 4, cudaMemcpyDeviceToHost), "download");
    return y;
}

bool starts_with(const std::vector<float>& whole, const std::vector<float>& start) {
    return whole.size() >= start.size() && std::memcmp(whole.data(), start.data(), start.size() * 4) == 0;
}

void test_all_rates(const sk::StqPromptScratch& sc, cudaStream_t st, sk::StqPromptMode mode, const char* tag, double tol) {
    sk::stq_set_prompt_mode(mode);
    constexpr int rows = 256, K = 256, M = 17;
    const std::vector<float> x = make_inputs(M, K, 401);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) M * rows * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    std::vector<float> y_gpu((size_t) M * rows), y_f64((size_t) M * rows);
    double worst = 0.0;
    for (int n = 24; n <= 64; n += 2) {
        HostStqMat m;
        m.fill_random(rows, K, n, (uint32_t) (500 + n));
        m.upload();
        sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, rows, M, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync");
        need_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy y");
        const int tid = cpu::kStqPairTypeBase + (n - 24) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, M, y_f64.data(), rows);
        worst = std::max(worst, agg_rel_err(y_gpu.data(), y_f64.data(), y_gpu.size()));
    }
    check(worst < tol, std::string("prompt [") + tag + "] all 21 PAIR1 rates (24..64) vs CPU f64 (worst agg_rel=" +
                           std::to_string(worst) + ")");
    cudaFree(d_x);
    cudaFree(d_y);
}

void test_row_and_chunk_invariance(const sk::StqPromptScratch& sc, cudaStream_t st, sk::StqPromptMode mode,
                                   const char* tag, double tol) {
    sk::stq_set_prompt_mode(mode);
    struct Geo {
        const char* name;
        int64_t rows, K;
        int rate_n;
    };
    const Geo geos[] = {
        {"attn_qgkv 8704x6656 n=56", 8704, 6656, 56},
        {"attn_o    6656x4096 n=48", 6656, 4096, 48},
        {"ffn_gate  19968x6656 n=40", 19968, 6656, 40},
        {"ffn_down  6656x19968 n=48", 6656, 19968, 48},
        {"half tile 2176x4096 n=48", 2176, 4096, 48},   // its last 128 rows fill half a weight tile
    };
    const int Ms[] = {1, 16, 17, 64, 128, 129, 200, 303, 513, 640, 768};

    for (size_t gi = 0; gi < sizeof(geos) / sizeof(geos[0]); ++gi) {
        const Geo& g = geos[gi];
        HostStqMat m;
        m.fill_random(g.rows, g.K, g.rate_n, (uint32_t) (6000 + gi * 19));
        m.upload();

        constexpr int kFull = 2048;
        const std::vector<float> x = make_inputs(kFull, g.K, (uint32_t) (7000 + gi));
        float *d_x = nullptr, *d_y = nullptr;
        need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
        need_cuda(cudaMalloc(&d_y, (size_t) kFull * (size_t) g.rows * 4), "malloc y");
        need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");

        // Full 2048-row run.
        sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, g.rows, kFull, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync full");
        std::vector<float> y_full((size_t) kFull * (size_t) g.rows);
        need_cuda(cudaMemcpy(y_full.data(), d_y, y_full.size() * 4, cudaMemcpyDeviceToHost), "copy full");

        // FP64 parity on first 2 rows.
        std::vector<float> y_f64((size_t) 2 * (size_t) g.rows);
        const int tid = cpu::kStqPairTypeBase + (g.rate_n - 24) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), (int) g.K, (int) g.rows, x.data(),
                               (int) g.K, 2, y_f64.data(), (int) g.rows);
        const double rel = agg_rel_err(y_full.data(), y_f64.data(), y_f64.size());
        check(rel < tol, std::string("[") + tag + "] " + g.name + ": prompt vs CPU f64 (agg_rel=" + std::to_string(rel) + ")");

        bool inv_ok = true;
        int bad_M = 0;
        for (int M : Ms) {
            std::vector<float> yM((size_t) M * (size_t) g.rows);
            sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, g.rows, M, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync M");
            need_cuda(cudaMemcpy(yM.data(), d_y, yM.size() * 4, cudaMemcpyDeviceToHost), "copy M");
            if (std::memcmp(yM.data(), y_full.data(), yM.size() * 4) != 0) {
                inv_ok = false;
                if (!bad_M) bad_M = M;
            }
        }

        // Chunk-split invariance: 2048 vs (500 + 1548).
        constexpr int kSplit = 500;
        std::vector<float> y_split((size_t) kFull * (size_t) g.rows);
        sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, g.rows, kSplit, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync s0");
        need_cuda(cudaMemcpy(y_split.data(), d_y, (size_t) kSplit * (size_t) g.rows * 4, cudaMemcpyDeviceToHost), "copy s0");
        sk::stq_prompt_gemm(m.dev(), d_x + (size_t) kSplit * (size_t) g.K, false, d_y, g.rows, kFull - kSplit, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync s1");
        need_cuda(cudaMemcpy(y_split.data() + (size_t) kSplit * (size_t) g.rows, d_y,
                             (size_t) (kFull - kSplit) * (size_t) g.rows * 4, cudaMemcpyDeviceToHost),
                  "copy s1");
        const bool split_ok = std::memcmp(y_split.data(), y_full.data(), y_full.size() * 4) == 0;
        check(inv_ok && split_ok, std::string("[") + tag + "] " + g.name +
                                      ": bitwise row & chunk-split (2048 vs 500+1548) invariance" +
                                      (bad_M ? " (bad M=" + std::to_string(bad_M) + ")" : ""));

        cudaFree(d_x);
        cudaFree(d_y);
    }
}

void test_short_reads_match_strip_reads(const sk::StqPromptScratch& sc, cudaStream_t st) {
    sk::stq_set_prompt_mode(sk::StqPromptMode::Mxfp8All);
    constexpr int rows = 256, K = 256, kShortReadTokens = 17;
    constexpr uint64_t kFrozenHash = 0x6c2976898c727ff4ull;
    std::mt19937 rng(8800);
    std::vector<float> x((size_t) kStripReadTokens * K);
    for (float& v : x) v = portable_random(rng, -1024, 1024, 512);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) kStripReadTokens * rows * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    std::string mismatches; std::vector<float> short_reads;
    for (const int window : {16, 18})
        for (int n = window == 18 ? 44 : 24; n <= 64; n += 2) {
            HostStqMat m;
            m.fill_random(rows, K, n, (uint32_t) (8810 + n + window), window); m.zero_first_rows(32); m.upload();
            const auto read = [&](int M) {
                sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, rows, M, sc, st);
                return download(d_y, (size_t) M * rows, st);
            };
            const std::vector<float> y = read(kShortReadTokens);
            if (!starts_with(read(kStripReadTokens), y)) mismatches += " W" + std::to_string(window) + " n=" + std::to_string(n);
            short_reads.insert(short_reads.end(), y.begin(), y.end());
        }
    check(mismatches.empty(), "[mxfp8] short reads match strip reads at every rate and window" + mismatches);
    const uint64_t hash = basalt::core::fnv1a64(reinterpret_cast<const uint8_t*>(short_reads.data()), short_reads.size() * sizeof(float));
    char hex[17]; std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) hash);
    check(hash == kFrozenHash, std::string("[mxfp8] short reads match the frozen hash (") + hex + ")");
    cudaFree(d_x); cudaFree(d_y);
}

void test_short_norm_mlp_matches_strip_read(const sk::StqPromptScratch& sc, cudaStream_t st) {
    sk::stq_set_prompt_mode(sk::StqPromptMode::Mxfp8All);
    constexpr int E = 512, F = 8192, kLongestShortRead = 768;
    check(F > sc.max_rows * sk::StqPromptScratch::kStripRows / kLongestShortRead, "[mxfp8] the longest short read takes two gate/up launches");
    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 42, 8901); mup.fill_random(F, E, 48, 8902, 18); mdown.fill_random(E, F, 56, 8903, 18);
    mgate.upload(); mup.upload(); mdown.upload();
    const std::vector<float> x = make_inputs(kStripReadTokens, E, 8904), nw = make_inputs(1, E, 8905);
    float *d_x = nullptr, *d_nw = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x"); need_cuda(cudaMalloc(&d_nw, nw.size() * 4), "malloc nw");
    need_cuda(cudaMalloc(&d_y, x.size() * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    need_cuda(cudaMemcpy(d_nw, nw.data(), nw.size() * 4, cudaMemcpyHostToDevice), "copy nw");
    const auto read = [&](int M) {
        sk::stq_prompt_norm_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, d_nw, 1e-6f, d_y, E, M, sc, st);
        return download(d_y, (size_t) M * E, st);
    };
    const std::vector<float> strip_read = read(kStripReadTokens);
    for (const int M : {1, 64, 303, 640, kLongestShortRead})
        check(starts_with(strip_read, read(M)), "[mxfp8] stq_prompt_norm_mlp M=" + std::to_string(M) + " matches a strip read");
    cudaFree(d_x); cudaFree(d_nw); cudaFree(d_y);
}

void test_prompt_mlp(const sk::StqPromptScratch& sc, cudaStream_t st, sk::StqPromptMode mode, const char* tag,
                     double tol) {
    sk::stq_set_prompt_mode(mode);
    // Use F > kStripRows (4608 = 2048 + 2048 + 512) so multi-strip + partial tail strip are both exercised!
    constexpr int E = 512, F = 4608, kFull = 1300;
    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 48, 8001);
    mup.fill_random(F, E, 48, 8002);
    mdown.fill_random(E, F, 40, 8003);
    mgate.upload();
    mup.upload();
    mdown.upload();

    const std::vector<float> x = make_inputs(kFull, E, 8100);
    const std::vector<float> nw = make_inputs(1, E, 8105);
    float *d_x = nullptr, *d_nw = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    need_cuda(cudaMalloc(&d_nw, nw.size() * 4), "malloc nw");
    need_cuda(cudaMalloc(&d_y, (size_t) kFull * E * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    need_cuda(cudaMemcpy(d_nw, nw.data(), nw.size() * 4, cudaMemcpyHostToDevice), "copy nw");

    sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, kFull, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp full");
    std::vector<float> y_full((size_t) kFull * E);
    need_cuda(cudaMemcpy(y_full.data(), d_y, y_full.size() * 4, cudaMemcpyDeviceToHost), "copy mlp full");

    // CPU f64 reference on first 2 rows.
    const int tid48 = cpu::kStqPairTypeBase + (48 - 24) / 2;
    const int tid40 = cpu::kStqPairTypeBase + (40 - 24) / 2;
    std::vector<float> g_ref(2 * F), u_ref(2 * F), h_ref(2 * F), y_ref(2 * E);
    cpu::stq_dense_ref_f64(tid48, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x.data(), E, 2, g_ref.data(), F);
    cpu::stq_dense_ref_f64(tid48, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x.data(), E, 2, u_ref.data(), F);
    for (size_t i = 0; i < h_ref.size(); ++i) h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
    cpu::stq_dense_ref_f64(tid40, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 2, y_ref.data(), E);
    const double rel = agg_rel_err(y_full.data(), y_ref.data(), y_ref.size());
    check(rel < tol, std::string("[") + tag + "] stq_prompt_mlp multi-strip (F=4608) parity vs f64 (agg_rel=" +
                         std::to_string(rel) + ")");

    // Chunk split invariance: 1300 vs (77 + 1223).
    std::vector<float> y_split((size_t) kFull * E);
    sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, 77, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp s0");
    need_cuda(cudaMemcpy(y_split.data(), d_y, (size_t) 77 * E * 4, cudaMemcpyDeviceToHost), "copy mlp s0");
    sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x + (size_t) 77 * E, false, d_y, E, kFull - 77, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp s1");
    need_cuda(cudaMemcpy(y_split.data() + (size_t) 77 * E, d_y, (size_t) (kFull - 77) * E * 4, cudaMemcpyDeviceToHost), "copy mlp s1");
    check(std::memcmp(y_split.data(), y_full.data(), y_full.size() * 4) == 0,
          std::string("[") + tag + "] stq_prompt_mlp bitwise chunk-split (1300 vs 77+1223) invariance");

    // Stage-3 fused RMS norm + MLP parity against separate stq_rms_norm_f32 + stq_prompt_mlp.
    float* d_xn = nullptr;
    need_cuda(cudaMalloc(&d_xn, x.size() * 4), "malloc xn");
    sk::stq_rms_norm_f32(d_x, d_nw, 1e-6f, kFull, E, d_xn, st);
    sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_xn, false, d_y, E, kFull, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync sep norm mlp");
    std::vector<float> y_sep((size_t) kFull * E), y_fus((size_t) kFull * E);
    need_cuda(cudaMemcpy(y_sep.data(), d_y, y_sep.size() * 4, cudaMemcpyDeviceToHost), "copy sep");
    sk::stq_prompt_norm_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, d_nw, 1e-6f, d_y, E, kFull, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync fused norm mlp");
    need_cuda(cudaMemcpy(y_fus.data(), d_y, y_fus.size() * 4, cudaMemcpyDeviceToHost), "copy fus");
    const double rel_fus = agg_rel_err(y_fus.data(), y_sep.data(), y_sep.size());
    check(rel_fus < 1e-4, std::string("[") + tag + "] stq_prompt_norm_mlp fused vs separate (agg_rel=" +
                              std::to_string(rel_fus) + ")");

    cudaFree(d_xn);
    cudaFree(d_x);
    cudaFree(d_nw);
    cudaFree(d_y);
}

// ---- Register-resident MMA throughput probe (O1 selection evidence) -------------------------------------------------
// Measures the raw issue rate of the four MMA forms on the current card, with no shared memory or global traffic in the
// inner loop, so the winner is a property of the tensor pipe rather than of a GEMM's feeding code.

constexpr int kProbeChains = 8;
constexpr int kProbeWarps = 8;
constexpr int kProbeThreads = kProbeWarps * 32;
constexpr int kProbeIters = 1024;
constexpr int kProbeReps = 32;

__device__ __forceinline__ void probe_f16_f32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void probe_f16_f16(uint32_t (&d)[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void probe_fp8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    __trap();
#endif
}
__device__ __forceinline__ void probe_i8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int KIND>
__global__ void __launch_bounds__(kProbeThreads) mma_probe_kernel(float* out, unsigned long long iters) {
    const uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    const uint32_t b0 = 0x08080808u, b1 = 0x08080808u;
    if constexpr (KIND == 0) {
        float c[kProbeChains][4] = {};
        for (unsigned long long it = 0; it < iters; ++it)
#pragma unroll
            for (int k = 0; k < kProbeChains; ++k) probe_f16_f32(c[k], a0, a1, a2, a3, b0, b1);
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < kProbeChains; ++k) sum += c[k][0] + c[k][1] + c[k][2] + c[k][3];
        out[(size_t) blockIdx.x * blockDim.x + threadIdx.x] = sum;
    } else if constexpr (KIND == 1) {
        uint32_t c[kProbeChains][2] = {};
        for (unsigned long long it = 0; it < iters; ++it)
#pragma unroll
            for (int k = 0; k < kProbeChains; ++k) probe_f16_f16(c[k], a0, a1, a2, a3, b0, b1);
        uint32_t sum = 0;
#pragma unroll
        for (int k = 0; k < kProbeChains; ++k) sum += c[k][0] + c[k][1];
        out[(size_t) blockIdx.x * blockDim.x + threadIdx.x] = (float) (sum & 0xffffu);
    } else if constexpr (KIND == 2) {
        float c[kProbeChains][4] = {};
        for (unsigned long long it = 0; it < iters; ++it)
#pragma unroll
            for (int k = 0; k < kProbeChains; ++k) probe_fp8(c[k], a0, a1, a2, a3, b0, b1);
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < kProbeChains; ++k) sum += c[k][0] + c[k][1] + c[k][2] + c[k][3];
        out[(size_t) blockIdx.x * blockDim.x + threadIdx.x] = sum;
    } else {
        int c[kProbeChains][4] = {};
        for (unsigned long long it = 0; it < iters; ++it)
#pragma unroll
            for (int k = 0; k < kProbeChains; ++k) probe_i8(c[k], a0, a1, a2, a3, b0, b1);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < kProbeChains; ++k) sum += c[k][0] + c[k][1] + c[k][2] + c[k][3];
        out[(size_t) blockIdx.x * blockDim.x + threadIdx.x] = (float) sum;
    }
}

void run_mma_probe() {
    int dev = 0, sms = 1;
    need_cuda(cudaGetDevice(&dev), "probe device");
    need_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "probe sms");
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    std::printf("\n=== MMA throughput probe (register-resident, sm_%d%d, %d SMs) ===\n", major, minor, sms);
    const int max_blocks = sms * 8;
    float* out = nullptr;
    need_cuda(cudaMalloc(&out, (size_t) max_blocks * kProbeThreads * sizeof(float)), "probe out");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    need_cuda(cudaEventCreate(&e0), "probe e0");
    need_cuda(cudaEventCreate(&e1), "probe e1");
    struct Kind {
        const char* name;
        int kind;
        double flop;
    };
    const Kind kinds[] = {
        {"m16n8k16 f32.f16.f16.f32", 0, 2.0 * 16 * 8 * 16},
        {"m16n8k16 f16.f16.f16.f16", 1, 2.0 * 16 * 8 * 16},
        {"m16n8k32 f32.e4m3.e4m3.f32", 2, 2.0 * 16 * 8 * 32},
        {"m16n8k32 s32.s8.s8.s32", 3, 2.0 * 16 * 8 * 32},
    };
    for (const Kind& kd : kinds) {
        if (kd.kind == 2 && (major < 8 || (major == 8 && minor < 9))) {
            std::printf("MMA PEAK %-28s: skipped (needs sm_89+)\n", kd.name);
            continue;
        }
        double best = 0.0;
        int best_per_sm = 0;
        for (int per_sm : {1, 2, 4, 8}) {
            const int blocks = sms * per_sm;
            auto launch = [&] {
                if (kd.kind == 0) mma_probe_kernel<0><<<blocks, kProbeThreads>>>(out, kProbeIters);
                else if (kd.kind == 1) mma_probe_kernel<1><<<blocks, kProbeThreads>>>(out, kProbeIters);
                else if (kd.kind == 2) mma_probe_kernel<2><<<blocks, kProbeThreads>>>(out, kProbeIters);
                else mma_probe_kernel<3><<<blocks, kProbeThreads>>>(out, kProbeIters);
            };
            for (int w = 0; w < 3; ++w) launch();
            need_cuda(cudaDeviceSynchronize(), "probe warmup");
            need_cuda(cudaEventRecord(e0), "probe record0");
            for (int r = 0; r < kProbeReps; ++r) launch();
            need_cuda(cudaEventRecord(e1), "probe record1");
            need_cuda(cudaEventSynchronize(e1), "probe sync");
            float ms = 0.f;
            need_cuda(cudaEventElapsedTime(&ms, e0, e1), "probe elapsed");
            const double mma_ops = (double) blocks * kProbeWarps * kProbeChains * (double) kProbeIters * kProbeReps;
            const double tflops = mma_ops * kd.flop / ((double) ms * 1e-3) / 1e12;
            if (tflops > best) {
                best = tflops;
                best_per_sm = per_sm;
            }
        }
        std::printf("MMA PEAK %-28s: %7.1f TFLOPS (best at %d blocks/SM)\n", kd.name, best, best_per_sm);
    }
    need_cuda(cudaEventDestroy(e0), "probe destroy e0");
    need_cuda(cudaEventDestroy(e1), "probe destroy e1");
    need_cuda(cudaFree(out), "probe free");
}

// ---- INT8 m16n8k32 fragment mapping self-check (A activation tile and B decoded-weight tile) ------------------------
// Fills swizzled shared tiles with a position-dependent byte pattern, loads the fragments exactly as stq_prompt_i8.cu
// does, and compares every lane's registers against the PTX m16n8k32.s8 row/column mapping. This is the one-hot /
// identity check for the B (weight) fragment's shared-memory layout.

__device__ __forceinline__ int fmap_sw(int row, int byte) { return row * 128 + (byte ^ ((row & 7) << 4)); }
__device__ __forceinline__ unsigned fmap_su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void fmap_ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void fmap_ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ unsigned fmap_word(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
    return (unsigned) b0 | ((unsigned) b1 << 8) | ((unsigned) b2 << 16) | ((unsigned) b3 << 24);
}

__global__ void i8_fragment_map_kernel(int* errors) {
    __shared__ __align__(16) uint8_t sa[16 * 128];
    __shared__ __align__(16) uint8_t sb[8 * 128];
    const int lane = (int) threadIdx.x;
    for (int i = lane; i < 16 * 128; i += 32) {
        const int r = i >> 7, k = i & 127;
        sa[fmap_sw(r, k)] = (uint8_t) ((r * 7 + k * 13 + 1) & 0xff);
    }
    for (int i = lane; i < 8 * 128; i += 32) {
        const int r = i >> 7, k = i & 127;
        sb[fmap_sw(r, k)] = (uint8_t) ((r * 11 + k * 5 + 3) & 0xff);
    }
    __syncwarp();
    const int g = lane >> 2, tig = lane & 3;
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    unsigned af[4];
    fmap_ldsm4(af[0], af[1], af[2], af[3], fmap_su(sa + fmap_sw(a_row, a_col)));
    const auto va = [](int r, int k) { return (uint8_t) ((r * 7 + k * 13 + 1) & 0xff); };
    const int k0 = 4 * tig, k8 = 16 + 4 * tig;
    const unsigned ea[4] = {
        fmap_word(va(g, k0), va(g, k0 + 1), va(g, k0 + 2), va(g, k0 + 3)),
        fmap_word(va(g + 8, k0), va(g + 8, k0 + 1), va(g + 8, k0 + 2), va(g + 8, k0 + 3)),
        fmap_word(va(g, k8), va(g, k8 + 1), va(g, k8 + 2), va(g, k8 + 3)),
        fmap_word(va(g + 8, k8), va(g + 8, k8 + 1), va(g + 8, k8 + 2), va(g + 8, k8 + 3)),
    };
    for (int i = 0; i < 4; ++i)
        if (af[i] != ea[i]) atomicAdd(errors, 1);
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;
    unsigned bf[2];
    fmap_ldsm2(bf[0], bf[1], fmap_su(sb + fmap_sw(b_row, b_col)));
    const auto vb = [](int r, int k) { return (uint8_t) ((r * 11 + k * 5 + 3) & 0xff); };
    const unsigned eb[2] = {
        fmap_word(vb(g, 4 * tig), vb(g, 4 * tig + 1), vb(g, 4 * tig + 2), vb(g, 4 * tig + 3)),
        fmap_word(vb(g, 16 + 4 * tig), vb(g, 16 + 4 * tig + 1), vb(g, 16 + 4 * tig + 2), vb(g, 16 + 4 * tig + 3)),
    };
    for (int i = 0; i < 2; ++i)
        if (bf[i] != eb[i]) atomicAdd(errors, 1);
}

void test_i8_fragment_mapping() {
    int* d_err = nullptr;
    need_cuda(cudaMalloc(&d_err, sizeof(int)), "fmap alloc");
    need_cuda(cudaMemset(d_err, 0, sizeof(int)), "fmap zero");
    i8_fragment_map_kernel<<<1, 32>>>(d_err);
    need_cuda(cudaDeviceSynchronize(), "fmap sync");
    int err = -1;
    need_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "fmap copy");
    cudaFree(d_err);
    check(err == 0, "INT8 m16n8k32 A/B ldmatrix fragment mapping (one-hot/identity lane check)");
}

// W18 (18-bit codeword window, rates 44..64): prompt GEMM parity in all three modes, and a fused MLP whose gate+up
// pair shares rate n = 48 but differs in window (W16 gate, W18 up), with a W18 down (n = 44).
void test_w18_prompt(const sk::StqPromptScratch& sc, cudaStream_t st) {
    struct ModeCase {
        sk::StqPromptMode mode;
        const char* tag;
        double tol;
    };
    const ModeCase gemm_modes[] = {
        {sk::StqPromptMode::Fp16, "fp16->f32", 1e-3},
        {sk::StqPromptMode::Hybrid, "fp16->f16", 2e-3},
        {sk::StqPromptMode::Mxfp8All, "mxfp8", 0.06},
        {sk::StqPromptMode::I8, "i8", 0.06},
    };
    constexpr int rows = 256, K = 256, M = 17;
    const std::vector<float> x = make_inputs(M, K, 4010);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "w18 prompt malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) M * rows * 4), "w18 prompt malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "w18 prompt copy x");
    for (const ModeCase& mc : gemm_modes) {
        sk::stq_set_prompt_mode(mc.mode);
        double worst = 0.0;
        for (int n : {44, 48, 56, 64}) {
            HostStqMat m;
            m.fill_random(rows, K, n, (uint32_t) (4020 + n), 18);
            m.upload();
            sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, rows, M, sc, st);
            need_cuda(cudaStreamSynchronize(st), "w18 prompt sync");
            std::vector<float> y((size_t) M * rows), y_f64((size_t) M * rows);
            need_cuda(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost), "w18 prompt copy y");
            const int tid = cpu::kStqPairW18TypeBase + (n - 44) / 2;
            cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, M,
                                   y_f64.data(), rows);
            worst = std::max(worst, agg_rel_err(y.data(), y_f64.data(), y.size()));
        }
        check(worst < mc.tol, std::string("prompt [") + mc.tag + " W18] rates 44..64 vs CPU f64 (worst agg_rel=" +
                                  std::to_string(worst) + ")");
    }
    cudaFree(d_x);
    cudaFree(d_y);

    const ModeCase mlp_modes[] = {
        {sk::StqPromptMode::Fp16, "fp16", 1.5e-3},
        {sk::StqPromptMode::Mxfp8All, "mxfp8", 0.08},
        {sk::StqPromptMode::I8, "i8", 0.08},
    };
    constexpr int E = 512, F = 1024, kFull = 64;
    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 48, 4101, 16);
    mup.fill_random(F, E, 48, 4102, 18);
    mdown.fill_random(E, F, 44, 4103, 18);
    mgate.upload();
    mup.upload();
    mdown.upload();
    const std::vector<float> xm = make_inputs(kFull, E, 4110);
    float *d_xm = nullptr, *d_ym = nullptr;
    need_cuda(cudaMalloc(&d_xm, xm.size() * 4), "w18 mlp malloc x");
    need_cuda(cudaMalloc(&d_ym, (size_t) kFull * E * 4), "w18 mlp malloc y");
    need_cuda(cudaMemcpy(d_xm, xm.data(), xm.size() * 4, cudaMemcpyHostToDevice), "w18 mlp copy x");
    for (const ModeCase& mc : mlp_modes) {
        sk::stq_set_prompt_mode(mc.mode);
        sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_xm, false, d_ym, E, kFull, sc, st);
        need_cuda(cudaStreamSynchronize(st), "w18 mlp sync");
        std::vector<float> y((size_t) kFull * E), y_ref(2 * E);
        need_cuda(cudaMemcpy(y.data(), d_ym, y.size() * 4, cudaMemcpyDeviceToHost), "w18 mlp copy y");
        const int tg16 = cpu::kStqPairTypeBase + (48 - 24) / 2;
        const int tu18 = cpu::kStqPairW18TypeBase + (48 - 44) / 2;
        const int td18 = cpu::kStqPairW18TypeBase + (44 - 44) / 2;
        std::vector<float> g_ref(2 * F), u_ref(2 * F), h_ref(2 * F);
        cpu::stq_dense_ref_f64(tg16, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, xm.data(), E, 2,
                               g_ref.data(), F);
        cpu::stq_dense_ref_f64(tu18, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, xm.data(), E, 2,
                               u_ref.data(), F);
        for (size_t i = 0; i < h_ref.size(); ++i)
            h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
        cpu::stq_dense_ref_f64(td18, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 2,
                               y_ref.data(), E);
        const double rel = agg_rel_err(y.data(), y_ref.data(), y_ref.size());
        check(rel < mc.tol, std::string("[") + mc.tag + " W16/W18 dual] stq_prompt_mlp parity vs f64 (agg_rel=" +
                                std::to_string(rel) + ")");
    }
    cudaFree(d_xm);
    cudaFree(d_ym);
}

// Exercise both the packed short read and the multi-strip gate/up path with mixed weight rates.
void test_mixed_rate_mlp(const sk::StqPromptScratch& sc, cudaStream_t st, const char* tag, double tol) {
    sk::stq_set_prompt_mode(sk::StqPromptMode::Mxfp8All);
    constexpr int E = 512, F = 4608;
    static_assert(F > sk::StqPromptScratch::kStripRows);
    struct Case {
        const char* name;
        int gate_n, up_n, down_n;
        int up_window = 16;
    };
    const Case cases[] = {
        {"gate 36 / up 44 / down 48", 36, 44, 48},
        {"gate 30 / up 38 / down 40", 30, 38, 40},
        {"W16 gate 36 / W18 up 48 / down 40", 36, 48, 40, 18},
    };
    for (const Case& c : cases) {
        HostStqMat mgate, mup, mdown;
        mgate.fill_random(F, E, c.gate_n, (uint32_t) (8200 + c.gate_n));
        mup.fill_random(F, E, c.up_n, (uint32_t) (8300 + c.up_n), c.up_window);
        mdown.fill_random(E, F, c.down_n, (uint32_t) (8400 + c.down_n));
        mgate.upload();
        mup.upload();
        mdown.upload();
        const int tid_g = cpu::kStqPairTypeBase + (c.gate_n - 24) / 2;
        const int tid_u = c.up_window == 18 ? cpu::kStqPairW18TypeBase + (c.up_n - 44) / 2
                                           : cpu::kStqPairTypeBase + (c.up_n - 24) / 2;
        const int tid_d = cpu::kStqPairTypeBase + (c.down_n - 24) / 2;
        for (int M : {128, 256, 640, 1024, 2048}) {
            const std::vector<float> x = make_inputs(M, E, (uint32_t) (8500 + M));
            float *d_x = nullptr, *d_y = nullptr;
            need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
            need_cuda(cudaMalloc(&d_y, (size_t) M * E * 4), "malloc y");
            need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");

            sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, M, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync mixed mlp");
            std::vector<float> y_full((size_t) M * E);
            need_cuda(cudaMemcpy(y_full.data(), d_y, y_full.size() * 4, cudaMemcpyDeviceToHost), "copy mixed mlp");

            // CPU f64 reference on the first 2 rows.
            std::vector<float> g_ref(2 * F), u_ref(2 * F), h_ref(2 * F), y_ref(2 * E);
            cpu::stq_dense_ref_f64(tid_g, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x.data(), E, 2,
                                   g_ref.data(), F);
            cpu::stq_dense_ref_f64(tid_u, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x.data(), E, 2,
                                   u_ref.data(), F);
            for (size_t i = 0; i < h_ref.size(); ++i)
                h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
            cpu::stq_dense_ref_f64(tid_d, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(),
                                   F, 2, y_ref.data(), E);
            const double rel = agg_rel_err(y_full.data(), y_ref.data(), y_ref.size());
            check(rel < tol, std::string("[") + tag + "] " + c.name + " M=" + std::to_string(M) +
                                 ": parity vs f64 (agg_rel=" + std::to_string(rel) + ")");

            // Chunk-split bitwise invariance: M vs 77 + (M - 77).
            const int s0 = std::min(77, M);
            std::vector<float> y_split((size_t) M * E);
            sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, s0, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync mixed s0");
            need_cuda(cudaMemcpy(y_split.data(), d_y, (size_t) s0 * E * 4, cudaMemcpyDeviceToHost), "copy mixed s0");
            sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x + (size_t) s0 * E, false, d_y, E, M - s0, sc,
                               st);
            need_cuda(cudaStreamSynchronize(st), "sync mixed s1");
            need_cuda(cudaMemcpy(y_split.data() + (size_t) s0 * E, d_y, (size_t) (M - s0) * E * 4,
                                 cudaMemcpyDeviceToHost),
                      "copy mixed s1");
            check(std::memcmp(y_split.data(), y_full.data(), y_full.size() * 4) == 0,
                  std::string("[") + tag + "] " + c.name + " M=" + std::to_string(M) +
                      ": bitwise chunk-split invariance");

            cudaFree(d_x);
            cudaFree(d_y);
        }
    }
}

// A small gate/up weight pool (128-row strip of two matrices) stays valid and matches the f64 reference.
void test_small_pool_mlp(cudaStream_t st, const char* tag, double tol) {
    sk::stq_set_prompt_mode(sk::StqPromptMode::Mxfp8All);
    constexpr int E = 512, F = 512, M = kStripReadTokens;
    const size_t sc_bytes = sk::stq_prompt_scratch_bytes(M, E, F);
    void* sc_buf = nullptr;
    need_cuda(cudaMalloc(&sc_buf, sc_bytes), "malloc small scratch");
    sk::StqPromptScratch sc;
    sk::stq_prompt_scratch_init(sc, sc_buf, M, E, F);
    const auto mxfp8_bytes = [](size_t values) { return values + values / 32; };
    constexpr size_t kActivations = M * (2 * E + F), kStripOfTwo = 2 * 128 * E, kAlignmentBytes = 512;
    sc.mlp_pool_bytes = mxfp8_bytes(kActivations + kStripOfTwo) + kAlignmentBytes;

    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 36, 8601);
    mup.fill_random(F, E, 44, 8602);
    mdown.fill_random(E, F, 48, 8603);
    mgate.upload();
    mup.upload();
    mdown.upload();

    const std::vector<float> x = make_inputs(M, E, 8604);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) M * E * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");

    sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, M, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync small pool mlp");
    std::vector<float> y_gpu((size_t) M * E);
    need_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy small pool mlp");

    const int tid_g = cpu::kStqPairTypeBase + (36 - 24) / 2;
    const int tid_u = cpu::kStqPairTypeBase + (44 - 24) / 2;
    const int tid_d = cpu::kStqPairTypeBase + (48 - 24) / 2;
    std::vector<float> g_ref(2 * F), u_ref(2 * F), h_ref(2 * F), y_ref(2 * E);
    cpu::stq_dense_ref_f64(tid_g, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x.data(), E, 2,
                           g_ref.data(), F);
    cpu::stq_dense_ref_f64(tid_u, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x.data(), E, 2,
                           u_ref.data(), F);
    for (size_t i = 0; i < h_ref.size(); ++i)
        h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
    cpu::stq_dense_ref_f64(tid_d, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 2,
                           y_ref.data(), E);
    const double rel = agg_rel_err(y_gpu.data(), y_ref.data(), y_ref.size());
    check(rel < tol, std::string("[") + tag + "] small-pool single-buffered strips parity vs f64 (agg_rel=" +
                         std::to_string(rel) + ")");

    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(sc_buf);
}

void run_bench(const sk::StqPromptScratch& sc, cudaStream_t st) {
    std::printf("\n=== Dense STQ PAIR1 Prompt GEMM Microbenchmark (actual effective modes on this GPU) ===\n");
    struct Case {
        const char* name;
        int64_t rows, K;
    };
    const Case cases[] = {
        {"attn_qgkv 8704x6656", 8704, 6656},
        {"attn_o    6656x4096", 6656, 4096},
        {"ffn_gate  19968x6656", 19968, 6656},
        {"ffn_down  6656x19968", 6656, 19968},
    };
    const int Ms[] = {17, 64, 300, 512, 640, 768, 2048};
    struct ModeEntry {
        sk::StqPromptMode requested;
        const char* label;
    };
    const ModeEntry all_modes[] = {
        {sk::StqPromptMode::Fp16, "fp16->f32"},
        {sk::StqPromptMode::Fp16Acc, "fp16->f16"},
        {sk::StqPromptMode::Mxfp8All, "mxfp8"},
        {sk::StqPromptMode::I8, "i8      "},
    };
    std::vector<ModeEntry> modes;
    const sk::StqPromptMode prev_mode = sk::stq_prompt_mode();
    for (const ModeEntry& e : all_modes) {
        sk::stq_set_prompt_mode(e.requested);
        if (sk::stq_prompt_effective_mode() == e.requested) {
            modes.push_back(e);
        } else {
            std::printf("skip benchmark [%s]: requested -> effective %s on this GPU\n", e.label,
                        sk::stq_prompt_mode_name(sk::stq_prompt_effective_mode()));
        }
    }
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, (size_t) 2048 * 19968 * 4), "bench x");
    need_cuda(cudaMalloc(&d_y, (size_t) 2048 * 19968 * 4), "bench y");
    need_cuda(cudaMemset(d_x, 0x3f, (size_t) 2048 * 19968 * 4), "init x");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    need_cuda(cudaEventCreate(&e0), "e0");
    need_cuda(cudaEventCreate(&e1), "e1");

    for (const Case& c : cases) {
        HostStqMat m;
        m.fill_random(c.rows, c.K, 48, 9900);
        m.upload();
        std::printf("\n%s (n=48 / 3.0 bpw):\n", c.name);
        for (int M : Ms) {
            std::printf("  M=%4d:", M);
            for (const ModeEntry& me : modes) {
                sk::stq_set_prompt_mode(me.requested);
                for (int w = 0; w < 3; ++w) sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, c.rows, M, sc, st);
                need_cuda(cudaStreamSynchronize(st), "warm");
                constexpr int kIter = 10;
                need_cuda(cudaEventRecord(e0, st), "r0");
                for (int it = 0; it < kIter; ++it) sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, c.rows, M, sc, st);
                need_cuda(cudaEventRecord(e1, st), "r1");
                need_cuda(cudaEventSynchronize(e1), "sync");
                float ms = 0.f;
                need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                const double avg_ms = (double) ms / kIter;
                const double tflops = 2.0 * (double) M * (double) c.rows * (double) c.K / (avg_ms * 1e9);
                std::printf("  [%s %6.3f ms (%5.1f TF/s)]", me.label, avg_ms, tflops);
            }
            std::printf("\n");
        }
    }
    sk::stq_set_prompt_mode(prev_mode);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_x);
    cudaFree(d_y);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool bench = false, mma_only = false, profile_one = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        if (std::strcmp(argv[i], "--mma-probe") == 0) mma_only = true;
        if (std::strcmp(argv[i], "--profile-one") == 0) profile_one = true;
    }

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    std::printf("device sm_%d%d: requested/effective prompt modes:\n", major, minor);
    const sk::StqPromptMode env_requested = sk::stq_prompt_mode();
    for (const sk::StqPromptMode m : {sk::StqPromptMode::Fp16, sk::StqPromptMode::Fp16Acc, sk::StqPromptMode::Hybrid,
                                     sk::StqPromptMode::Mxfp8All, sk::StqPromptMode::I8, sk::StqPromptMode::Fp8}) {
        sk::stq_set_prompt_mode(m);
        const sk::StqPromptMode e = sk::stq_prompt_effective_mode();
        std::printf("  %-8s -> %-8s%s\n", sk::stq_prompt_mode_name(m), sk::stq_prompt_mode_name(e),
                    e == m ? "" : " (capability fallback)");
    }
    const auto effective_of = [](sk::StqPromptMode m) {
        sk::stq_set_prompt_mode(m);
        return sk::stq_prompt_effective_mode();
    };
    const bool mxfp8_ok = effective_of(sk::StqPromptMode::Mxfp8All) == sk::StqPromptMode::Mxfp8All;
    const bool hybrid_ok = effective_of(sk::StqPromptMode::Hybrid) == sk::StqPromptMode::Hybrid;
    const bool i8_ok = effective_of(sk::StqPromptMode::I8) == sk::StqPromptMode::I8;
    const bool fp8_ok = effective_of(sk::StqPromptMode::Fp8) == sk::StqPromptMode::Fp8;
    if (mma_only) {
        run_mma_probe();
        return g_failures ? 1 : 0;
    }

    sk::stq_dense_prepare_device();
    cudaStream_t st = nullptr;
    need_cuda(cudaStreamCreate(&st), "create stream");

    const size_t sc_bytes = sk::stq_prompt_scratch_bytes(2048, 6656, 19968);
    void* sc_buf = nullptr;
    need_cuda(cudaMalloc(&sc_buf, sc_bytes), "malloc scratch");
    sk::StqPromptScratch sc;
    sk::stq_prompt_scratch_init(sc, sc_buf, 2048, 6656, 19968);
    if (profile_one) {
        HostStqMat m;
        m.fill_random(8704, 6656, 48, 9900);
        m.upload();
        float *d_x = nullptr, *d_y = nullptr;
        need_cuda(cudaMalloc(&d_x, (size_t) 2048 * 6656 * 4), "profile x");
        need_cuda(cudaMalloc(&d_y, (size_t) 2048 * 8704 * 4), "profile y");
        need_cuda(cudaMemset(d_x, 0x3f, (size_t) 2048 * 6656 * 4), "profile init");
        sk::stq_set_prompt_mode(env_requested);
        const sk::StqPromptMode eff = sk::stq_prompt_effective_mode();
        std::printf("profile-one effective mode=%s (set BASALT_GLIMMER_STQ_PROMPT to select)\n", sk::stq_prompt_mode_name(eff));
        for (int i = 0; i < 2; ++i) sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, 8704, 2048, sc, st);
        need_cuda(cudaStreamSynchronize(st), "profile sync");
        cudaFree(d_x);
        cudaFree(d_y);
        cudaFree(sc_buf);
        cudaStreamDestroy(st);
        return 0;
    }
    test_i8_fragment_mapping();

    // Baseline FP16->FP32 reference path.
    test_all_rates(sc, st, sk::StqPromptMode::Fp16, "fp16->f32", 1e-3);
    // O2: explicit FP16-accumulate path on every card (also the Ada fallback of Hybrid/Mxfp8All).
    test_all_rates(sc, st, sk::StqPromptMode::Fp16Acc, "fp16->f16", 2e-3);
    // Fallback assertions for MXFP8-dependent requested modes.
    if (!hybrid_ok) {
        check(effective_of(sk::StqPromptMode::Hybrid) == sk::StqPromptMode::Fp16Acc, "Hybrid without MXFP8 resolves to Fp16Acc");
        std::printf("skip prompt [hybrid]: MXFP8 needs sm_12.x; effective fallback is fp16acc (tested above)\n");
    } else {
        test_all_rates(sc, st, sk::StqPromptMode::Hybrid, "hybrid-attn-fp16acc", 2e-3);
    }
    if (!mxfp8_ok) {
        check(effective_of(sk::StqPromptMode::Mxfp8All) == sk::StqPromptMode::Fp16Acc, "Mxfp8All without MXFP8 resolves to Fp16Acc");
        std::printf("skip prompt [mxfp8]: MXFP8 needs sm_12.x; effective fallback is fp16acc (tested above)\n");
    } else {
        test_all_rates(sc, st, sk::StqPromptMode::Mxfp8All, "mxfp8", 0.06);
    }

    test_row_and_chunk_invariance(sc, st, sk::StqPromptMode::Fp16, "fp16->f32", 1e-3);
    test_row_and_chunk_invariance(sc, st, sk::StqPromptMode::Fp16Acc, "fp16->f16", 2e-3);
    if (hybrid_ok) test_row_and_chunk_invariance(sc, st, sk::StqPromptMode::Hybrid, "hybrid", 2e-3);
    else test_row_and_chunk_invariance(sc, st, sk::StqPromptMode::Hybrid, "hybrid-fallback->fp16acc", 2e-3);
    if (mxfp8_ok) test_row_and_chunk_invariance(sc, st, sk::StqPromptMode::Mxfp8All, "mxfp8", 0.06);
    else std::printf("skip prompt [mxfp8] row & chunk-split invariance: MXFP8 needs sm_12.x; fp16acc invariance tested above\n");
    test_prompt_mlp(sc, st, sk::StqPromptMode::Fp16, "fp16", 1.5e-3);
    test_prompt_mlp(sc, st, sk::StqPromptMode::Fp16Acc, "fp16acc", 2e-3);
    if (mxfp8_ok) test_prompt_mlp(sc, st, sk::StqPromptMode::Mxfp8All, "mxfp8", 0.08);
    else { std::printf("skip MLP [mxfp8]: MXFP8 needs sm_12.x; fp16acc MLP tested above\n"); test_prompt_mlp(sc, st, sk::StqPromptMode::Hybrid, "hybrid-fallback->fp16acc", 2e-3); }
    if (hybrid_ok) test_prompt_mlp(sc, st, sk::StqPromptMode::Hybrid, "hybrid-mxfp8", 0.08);
    {   // the weight strips in the spare memory, wider than the pool's
        sk::StqPromptScratch wide = sc; void* spare = nullptr;
        wide.spare_bytes = (size_t) 2048 * 19968 * 4;
        need_cuda(cudaMalloc(&spare, wide.spare_bytes), "malloc spare");
        wide.spare = static_cast<uint8_t*>(spare);
        test_row_and_chunk_invariance(wide, st, sk::StqPromptMode::Mxfp8All, "mxfp8, spare strips", 0.06);
        cudaFree(spare);
    }
    if (mxfp8_ok) { test_short_reads_match_strip_reads(sc, st); test_short_norm_mlp_matches_strip_read(sc, st); }
    else std::printf("skip prompt [mxfp8 short reads]: MXFP8 needs sm_12.x; effective fallback is fp16acc\n");
    test_w18_prompt(sc, st);
    test_mixed_rate_mlp(sc, st, "mxfp8 mixed-rate", 0.08);
    test_small_pool_mlp(st, "mxfp8 small pool", 0.08);
    if (i8_ok) { test_all_rates(sc, st, sk::StqPromptMode::I8, "i8", 0.06); test_row_and_chunk_invariance(sc, st, sk::StqPromptMode::I8, "i8", 0.06); test_prompt_mlp(sc, st, sk::StqPromptMode::I8, "i8", 0.08); }
    else if (effective_of(sk::StqPromptMode::I8) == sk::StqPromptMode::Mxfp8All) std::printf("skip prompt [i8]: Ada INT8 needs sm_89; Blackwell keeps MXFP8\n");
    else std::printf("skip prompt [i8]: Ada INT8 needs sm_89; effective fallback is fp16\n");
    std::printf("skip prompt [fp8]: register probe puts plain E4M3 below the 1.1x FP16-accumulate gate; effective fallback is fp16\n");
    if (bench) { run_mma_probe(); run_bench(sc, st); }

    cudaFree(sc_buf);
    cudaStreamDestroy(st);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
