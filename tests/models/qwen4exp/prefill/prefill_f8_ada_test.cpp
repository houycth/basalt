// tests/models/qwen4exp/prefill/prefill_f8_ada_test.cpp - the A3B hyper-connection up product on the FP8 path
// (gr_up_mix_f8, the kernel layer.cpp's f8 branch calls) against a double reference over the same E4M3 codes and
// scales.  The Flash-shape prefill_hc_up_mix_test does not reach this kernel: gr_up_mix_f8 is instantiated for the
// 2048/256 shape only, so this test sets the A3B shape explicitly and checks the product, the row scales and the
// mix at one- and two-block token counts.
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
#include "basalt/kernels/fp8_gemm.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace P = basalt::prefill;
namespace K = basalt::kernels;
using basalt::models::qwen4exp::kA3bShape;

namespace {

constexpr int N = 2048, HC = 4, D = N * HC, LR = 256;

uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
double f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float e4m3(uint8_t b) {
    const float s = (b >> 7) ? -1.0f : 1.0f;
    const int e = (b >> 3) & 15, m = b & 7;
    if (e == 0) return s * (m / 8.0f) * (1.0f / 64.0f);
    if (e == 15 && m == 7) return 0.0f;   // NaN, never written by the quantizer
    return s * (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7);
}
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; }
}

}  // namespace

int main() {
    basalt::models::qwen4exp::active_shape_index_ref() = kA3bShape;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t st;
    cudaStreamCreate(&st);

    std::vector<float> wf((size_t) D * LR);
    for (auto& v : wf) v = 0.05f * nd(rng);
    float* dwf = nullptr;
    void* dwact = nullptr;
    uint8_t* dwq = nullptr;
    float* dws = nullptr;
    uint16_t* dws16 = nullptr;
    cudaMalloc((void**) &dwf, wf.size() * 4);
    const size_t wact_bytes = P::fp8::act_bytes(D, LR);
    cudaMalloc(&dwact, wact_bytes);
    dwq = (uint8_t*) dwact;
    dws = P::fp8::act_scales(dwact, D, LR);
    cudaMalloc((void**) &dws16, (size_t) D * 2);
    cudaMemcpy(dwf, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice);
    P::fp8::quantize(dwf, D, LR, LR, dwact, st);
    std::vector<float> sh((size_t) D);
    cudaMemcpyAsync(sh.data(), dws, sh.size() * 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    std::vector<uint16_t> sh16((size_t) D);
    for (int i = 0; i < D; ++i) sh16[i] = bf16(sh[i]);
    cudaMemcpyAsync(dws16, sh16.data(), sh16.size() * 2, cudaMemcpyHostToDevice, st);
    std::vector<uint8_t> wq(wf.size());
    cudaMemcpy(wq.data(), dwq, wq.size(), cudaMemcpyDeviceToHost);

    const int Ts[] = {1, 7, 33, 200};
    for (int T : Ts) {
        std::vector<float> lo((size_t) T * LR), rs((size_t) T * HC), wn((size_t) D);
        std::vector<uint16_t> R((size_t) T * D);
        for (auto& v : lo) {
            const float x = 2.0f * nd(rng);
            v = x / (1.0f + std::exp(-x)) * HC;   // the kernel divides by HC, then silus
        }
        for (auto& v : R) v = bf16(0.7f * nd(rng));
        for (auto& v : rs) v = 1.0f + 0.25f * std::fabs(nd(rng));
        for (auto& v : wn) v = 1.0f + 0.3f * nd(rng);
        void *dlo = nullptr, *dR = nullptr, *drs = nullptr, *dwn = nullptr, *dmix = nullptr, *dplane = nullptr;
        cudaMalloc(&dlo, lo.size() * 4);
        cudaMalloc(&dR, R.size() * 2);
        cudaMalloc(&drs, rs.size() * 4);
        cudaMalloc(&dwn, wn.size() * 4);
        cudaMalloc(&dmix, (size_t) T * N * 4);
        const size_t plane = P::i8::plane_bytes(T, LR);
        cudaMalloc(&dplane, plane);
        cudaMemcpy(dlo, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dR, R.data(), R.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(drs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(dplane, 0, plane);
        P::gr_up_mix_f8((const float*) dlo, (uint8_t*) dplane, P::i8::plane_scales(dplane, T, LR), dwq, dws16,
                        (const uint16_t*) dR, (const float*) drs, (const float*) dwn, (float*) dmix, nullptr, nullptr,
                        T, st);
        cudaStreamSynchronize(st);
        std::vector<uint8_t> act((size_t) T * LR);
        std::vector<float> asc((size_t) T);
        std::vector<float> got((size_t) T * N);
        std::vector<uint16_t> Rh((size_t) T * D);
        cudaMemcpy(act.data(), dplane, act.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(asc.data(), P::i8::plane_scales(dplane, T, LR), asc.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got.data(), dmix, got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(Rh.data(), dR, Rh.size() * 2, cudaMemcpyDeviceToHost);

        double worst = 0.0, ref = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < N; ++d) {
                double s = 0.0;
                for (int c = 0; c < HC; ++c) {
                    const int row = c * N + d;
                    double g = 0.0;
                    for (int k = 0; k < LR; ++k)
                        g += (double) e4m3(act[(size_t) t * LR + k]) * (double) e4m3(wq[(size_t) row * LR + k]);
                    g *= (double) asc[t] * (double) f32(sh16[row]);
                    const double x = (double) f32(Rh[(size_t) t * D + row]) *
                                     (double) rs[(size_t) t * HC + c] * (double) wn[row];
                    s += x / (1.0 + std::exp(-g));
                }
                s /= HC;
                const double y = got[(size_t) t * N + d];
                worst = std::fmax(worst, std::fabs(y - s));
                ref = std::fmax(ref, std::fabs(s));
            }
        }
        const double rel = ref > 0 ? worst / ref : 0.0;
        const bool ok = rel < 2.0e-3;
        check(ok, "gr_up_mix_f8 within 2e-3 of the double reference");
        std::printf("%s T=%-4d gr_up_mix_f8 vs double: max abs %.3e of %.3e (rel %.2e)\n", ok ? "ok  " : "FAIL", T,
                    worst, ref, rel);
        cudaFree(dlo); cudaFree(dR); cudaFree(drs); cudaFree(dwn); cudaFree(dmix); cudaFree(dplane);
    }
    cudaFree(dwact); cudaFree(dws16); cudaFree(dwf);

    // ---- hc_read_f8: the norm, the injection logits and the E4M3 image of the normed rows
    for (int T : {1, 7, 33}) {
        const float eps = 1e-6f;
        std::vector<uint16_t> R((size_t) T * D), winj((size_t) HC * D);
        std::vector<float> wn((size_t) D);
        for (auto& v : R) v = bf16(0.7f * nd(rng));
        for (auto& v : wn) v = 1.0f + 0.3f * nd(rng);
        for (auto& v : winj) v = bf16(0.05f * nd(rng));
        void *dR = nullptr, *dwn = nullptr, *dwi = nullptr, *dinj = nullptr, *drs = nullptr, *dplane = nullptr;
        cudaMalloc(&dR, R.size() * 2);
        cudaMalloc(&dwn, wn.size() * 4);
        cudaMalloc(&dwi, winj.size() * 2);
        cudaMalloc(&dinj, (size_t) T * HC * 4);
        cudaMalloc(&drs, (size_t) T * HC * 4);
        const size_t plane = P::i8::plane_bytes(T, D);
        cudaMalloc(&dplane, plane);
        cudaMemcpy(dR, R.data(), R.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dwi, winj.data(), winj.size() * 2, cudaMemcpyHostToDevice);
        cudaMemset(dplane, 0, plane);
        P::hc_read_f8((uint16_t*) dR, nullptr, (float*) dinj, (const float*) dwn, (const uint16_t*) dwi, eps,
                      (float*) drs, (uint8_t*) dplane, P::i8::plane_scales(dplane, T, D), T, st, nullptr);
        cudaStreamSynchronize(st);
        std::vector<float> inj((size_t) T * HC), rsh((size_t) T * HC), xsh((size_t) T);
        std::vector<uint8_t> act((size_t) T * D);
        cudaMemcpy(inj.data(), dinj, inj.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(rsh.data(), drs, rsh.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(xsh.data(), P::i8::plane_scales(dplane, T, D), xsh.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(act.data(), dplane, act.size(), cudaMemcpyDeviceToHost);

        double worst_inj = 0, ref_inj = 0, worst_rs = 0, ref_rs = 0, worst_z = 0, ref_z = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<double> z((size_t) D), rs(HC);
            for (int c = 0; c < HC; ++c) {
                double ssc = 0.0;
                for (int i = 0; i < N; ++i) {
                    const double v = f32(R[(size_t) t * D + c * N + i]);
                    ssc += v * v;
                }
                rs[c] = 1.0 / std::sqrt(ssc / N + eps);
                worst_rs = std::fmax(worst_rs, std::fabs(rsh[(size_t) t * HC + c] - rs[c]));
                ref_rs = std::fmax(ref_rs, std::fabs(rs[c]));
                for (int i = 0; i < N; ++i) {
                    const double v = f32(R[(size_t) t * D + c * N + i]);
                    z[(size_t) c * N + i] = v * rs[c] * (double) wn[c * N + i];
                }
            }
            for (int j = 0; j < HC; ++j) {
                double d = 0.0;
                for (int i = 0; i < D; ++i) d += z[i] * f32(winj[(size_t) j * D + i]);
                worst_inj = std::fmax(worst_inj, std::fabs(inj[(size_t) t * HC + j] - d));
                ref_inj = std::fmax(ref_inj, std::fabs(d));
            }
            const double xs = xsh[t];
            for (int i = 0; i < D; ++i) {
                const double y = (double) e4m3(act[(size_t) t * D + i]) * xs;
                worst_z = std::fmax(worst_z, std::fabs(y - z[i]));
                ref_z = std::fmax(ref_z, std::fabs(z[i]));
            }
        }
        const bool ok = worst_inj / ref_inj < 2e-3 && worst_rs / ref_rs < 1e-4 && worst_z / ref_z < 6e-2;
        check(ok, "hc_read_f8 within tolerance of the double reference");
        std::printf("%s T=%-3d hc_read_f8: inj rel %.2e, rs rel %.2e, z8 rel %.2e\n", ok ? "ok  " : "FAIL", T,
                    worst_inj / ref_inj, worst_rs / ref_rs, worst_z / ref_z);
        cudaFree(dR); cudaFree(dwn); cudaFree(dwi); cudaFree(dinj); cudaFree(drs); cudaFree(dplane);
    }

    // ---- the int8 output head's product at the published pack's shape: 248,320 rows x 2,048, one token.
    // w8a8_head calls i8::gemm_segmented on the head plane (codes then one FP32 scale a row); this is that call
    // against a double reference over the same codes and scales.
    {
        const int64_t OUT = 248320, IN = 2048;
        std::vector<float> wf((size_t) OUT * IN), af((size_t) IN);
        for (auto& v : wf) v = 0.05f * nd(rng);
        for (auto& v : af) v = nd(rng);
        void *dwf = nullptr, *daf = nullptr, *wp = nullptr, *ap = nullptr, *dy = nullptr;
        const size_t wpb = P::i8::plane_bytes(OUT, IN), apb = P::i8::plane_bytes(1, IN);
        cudaMalloc(&dwf, wf.size() * 4);
        cudaMalloc(&daf, af.size() * 4);
        cudaMalloc(&wp, wpb);
        cudaMalloc(&ap, apb);
        cudaMalloc(&dy, (size_t) OUT * 4);
        cudaMemcpy(dwf, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(daf, af.data(), af.size() * 4, cudaMemcpyHostToDevice);
        P::i8::quantize(dwf, P::i8::In::F32, OUT, IN, IN, wp, st);
        P::i8::quantize(daf, P::i8::In::F32, 1, IN, IN, ap, st);
        const P::i8::Segment seg{wp, OUT, dy, OUT, nullptr};
        P::i8::gemm_segmented(&seg, 1, IN, ap, 1, P::i8::Epilogue::Store, st);
        cudaStreamSynchronize(st);
        std::vector<uint8_t> wph(wpb), aph(apb);
        std::vector<float> yh((size_t) OUT);
        cudaMemcpy(wph.data(), wp, wpb, cudaMemcpyDeviceToHost);
        cudaMemcpy(aph.data(), ap, apb, cudaMemcpyDeviceToHost);
        cudaMemcpy(yh.data(), dy, yh.size() * 4, cudaMemcpyDeviceToHost);
        const int8_t* wc = (const int8_t*) wph.data();
        const float* ws = (const float*) (wph.data() + ((size_t) OUT * IN + 15) / 16 * 16);
        const int8_t* ac = (const int8_t*) aph.data();
        const float* as = (const float*) (aph.data() + ((size_t) IN + 15) / 16 * 16);
        double worst = 0, ref = 0;
        for (int64_t r = 0; r < OUT; ++r) {
            int64_t sum = 0;
            for (int64_t k = 0; k < IN; ++k) sum += (int) wc[r * IN + k] * (int) ac[k];
            const double want = (double) sum * (double) as[0] * (double) ws[r];
            worst = std::fmax(worst, std::fabs((double) yh[(size_t) r] - want));
            ref = std::fmax(ref, std::fabs(want));
        }
        const double rel = worst / ref;
        const bool ok = rel < 1e-5;
        check(ok, "the int8 head product at 248320 x 2048 within 1e-5 of the double reference");
        std::printf("%s head 248320x2048 T=1: max abs %.3e of %.3e (rel %.2e)\n", ok ? "ok  " : "FAIL", worst, ref, rel);

        cudaFree(dwf); cudaFree(daf); cudaFree(wp); cudaFree(ap); cudaFree(dy);
    }

    cudaStreamDestroy(st);
    std::printf(g_fail ? "FAILED\n" : "all passed\n");
    return g_fail ? 1 : 0;
}
