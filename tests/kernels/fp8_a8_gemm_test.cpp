// tests/kernels/fp8_a8_gemm_test.cpp - the row-scaled E4M3 W8A8 products (kernels/fp8_gemm.hpp): against a double
// reference on the decoded codes and their scales, and a token's rows bit for bit when its token count changes.  The
// TMA forms run from compute capability 9.0, the Ada ones below it: both are the same contract.  Exit 77 without a GPU.
#include "basalt/kernels/fp8_gemm.hpp"

#include <cuda_runtime.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fp8 gemm test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int kTokens = 300;

// E4M3 (FN): 1 sign, 4 exponent bits of bias 7, 3 mantissa bits; 448 is the largest, 0x7f NaN
float f8(uint8_t c) {
    const float sign = (c >> 7) != 0 ? -1.0f : 1.0f;
    const int e = (c >> 3) & 0xf, m = c & 7;
    if (e == 0) return sign * (float) m / 8.0f * std::ldexp(1.0f, -6);
    if (e == 0xf && m == 7) return std::nanf("");
    return sign * (1.0f + (float) m / 8.0f) * std::ldexp(1.0f, e - 7);
}

uint16_t to_bf16(float v) {
    uint32_t u = std::bit_cast<uint32_t>(v);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return (uint16_t) u;
}

float from_bf16(uint16_t v) { return std::bit_cast<float>((uint32_t) v << 16); }

// a plane's codes and scales through the library's own quantizer (one FP32 scale a row, amax / 448)
void quantize(const std::vector<float>& x, int rows, int K, std::vector<uint8_t>& codes, std::vector<float>& scales) {
    float* dX = nullptr;
    uint8_t* dC = nullptr;
    float* dS = nullptr;
    ck(cudaMalloc(&dX, x.size() * 4), "malloc quantize in");
    ck(cudaMemcpy(dX, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy quantize in");
    ck(cudaMalloc(&dC, (size_t) rows * K), "malloc codes");
    ck(cudaMalloc(&dS, (size_t) rows * 4), "malloc scales");
    basalt::kernels::fp8_a8_quantize_f32(dX, K, rows, dC, dS, nullptr);
    ck(cudaDeviceSynchronize(), "quantize");
    codes.resize((size_t) rows * K);
    scales.resize((size_t) rows);
    ck(cudaMemcpy(codes.data(), dC, codes.size(), cudaMemcpyDeviceToHost), "copy codes");
    ck(cudaMemcpy(scales.data(), dS, scales.size() * 4, cudaMemcpyDeviceToHost), "copy scales");
    ck(cudaFree(dX), "free quantize in");
    ck(cudaFree(dC), "free codes");
    ck(cudaFree(dS), "free scales");
}

void run(const uint8_t* codes_w, const uint16_t* bf16_scales, int rows, int K, int tokens, const std::vector<uint8_t>& xcodes,
         const std::vector<float>& xscales, std::vector<float>& y) {
    void *dX = nullptr, *dXs = nullptr;
    float* dY = nullptr;
    ck(cudaMalloc(&dX, (size_t) tokens * K), "malloc X");
    ck(cudaMemcpy(dX, xcodes.data(), (size_t) tokens * K, cudaMemcpyHostToDevice), "copy X");
    ck(cudaMalloc(&dXs, (size_t) tokens * 4), "malloc x scales");
    ck(cudaMemcpy(dXs, xscales.data(), (size_t) tokens * 4, cudaMemcpyHostToDevice), "copy x scales");
    ck(cudaMalloc(&dY, (size_t) tokens * rows * 4), "malloc Y");
    basalt::kernels::Fp8A8Gemm g;
    g.x = (const uint8_t*) dX;
    g.x_scales = (const float*) dXs;
    g.w = codes_w;
    g.w_scales = bf16_scales;
    g.rows = rows;
    g.k = K;
    g.tokens = tokens;
    basalt::kernels::fp8_a8_gemm_f32(g, dY, nullptr);
    ck(cudaDeviceSynchronize(), "gemm");
    y.resize((size_t) tokens * rows);
    ck(cudaMemcpy(y.data(), dY, y.size() * 4, cudaMemcpyDeviceToHost), "copy Y");
    ck(cudaFree(dX), "free X");
    ck(cudaFree(dXs), "free x scales");
    ck(cudaFree(dY), "free Y");
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device - skipped\n");
        return 77;
    }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0;
    for (const auto& [rows, K] : {std::pair<int, int>{320, 2048}, {2048, 512}, {64, 4096}, {256, 8192}}) {
        std::vector<float> wf((size_t) rows * K);
        for (auto& v : wf) v = nd(rng);
        std::vector<uint8_t> wcodes;
        std::vector<float> wfloat_scales;
        quantize(wf, rows, K, wcodes, wfloat_scales);
        std::vector<uint16_t> wscales((size_t) rows);
        for (int r = 0; r < rows; ++r) wscales[(size_t) r] = to_bf16(wfloat_scales[(size_t) r]);
        void* dW = nullptr;
        ck(cudaMalloc(&dW, wcodes.size()), "malloc W");
        ck(cudaMemcpy(dW, wcodes.data(), wcodes.size(), cudaMemcpyHostToDevice), "copy W");
        void* dWs = nullptr;
        ck(cudaMalloc(&dWs, wscales.size() * 2), "malloc scales");
        ck(cudaMemcpy(dWs, wscales.data(), wscales.size() * 2, cudaMemcpyHostToDevice), "copy scales");
        std::vector<float> xf((size_t) kTokens * K);
        for (auto& v : xf) v = nd(rng);
        std::vector<uint8_t> xcodes;
        std::vector<float> xscales;
        quantize(xf, kTokens, K, xcodes, xscales);
        // each token alone: the rows a wider launch must reproduce
        std::vector<float> ref, y;
        for (int t = 0; t < kTokens; ++t) {
            const std::vector<uint8_t> one(xcodes.begin() + (size_t) t * K, xcodes.begin() + (size_t) (t + 1) * K);
            const std::vector<float> one_scale(xscales.begin() + t, xscales.begin() + t + 1);
            run((const uint8_t*) dW, (const uint16_t*) dWs, rows, K, 1, one, one_scale, y);
            ref.insert(ref.end(), y.begin(), y.end());
        }
        for (const int T : {1, kTokens, 5, 37, 130, 257}) {
            const std::vector<uint8_t> codes(xcodes.begin(), xcodes.begin() + (size_t) T * K);
            const std::vector<float> scales(xscales.begin(), xscales.begin() + T);
            run((const uint8_t*) dW, (const uint16_t*) dWs, rows, K, T, codes, scales, y);
            // the double reference on the decoded codes and both scales
            int64_t diff = 0;
            double worst = 0.0, sum = 0.0;
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < rows; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k)
                        acc += (double) f8(xcodes[(size_t) t * K + k]) * (double) f8(wcodes[(size_t) r * K + k]);
                    const double want = acc * (double) xscales[(size_t) t] * (double) from_bf16(wscales[(size_t) r]);
                    const size_t at = (size_t) t * rows + r;
                    worst = std::fmax(worst, std::fabs((double) y[at] - want));
                    sum = std::fmax(sum, std::fabs(want));
                    diff += ref[at] != y[at];
                }
            const double rel = sum > 0.0 ? worst / sum : 0.0;
            const bool ok = rel <= 2e-4 && diff == 0;
            if (!ok) ++bad;
            std::printf("%s   rows %d K %d T %d: worst |diff| %.3g of the largest |value| %.3g (rel %.2e), %lld values not "
                        "their one-token rows\n",
                        ok ? "ok" : "FAIL", rows, K, T, worst, sum, rel, (long long) diff);
        }
        ck(cudaFree(dW), "free W");
        ck(cudaFree(dWs), "free scales");
    }
    std::printf(bad ? "FAILED\n" : "all passed\n");
    return bad ? 1 : 0;
}
