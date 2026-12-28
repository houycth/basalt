// src/models/ergo/kernels/kernels_parity.cpp - the Ergo kernels against plain CPU references (double accumulation) at the
// model's geometry (8192 wide, 64 query heads over 8 key/value heads of 128): the gated residual, the squared ReLUs, the
// routed experts' normed sum, and the attention of a window layer and a full layer, whose rows must also come out the
// same bits whatever rows share their call. Prints a timing line per kernel. Exit 77 without a GPU.
#include "basalt/models/ergo/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include "basalt/platform/clock.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::ergo;

namespace {

std::mt19937 rng(7);
int failures = 0;

std::vector<float> randn(size_t n, float scale = 1.f) {
    std::normal_distribution<float> d(0.f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T) + 16);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

template <class T> T* dev_empty(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, n * sizeof(T) + 16);
    cudaMemset(p, 0, n * sizeof(T));
    return p;
}

template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, exponent = (h >> 10) & 31, mantissa = h & 1023;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) bits = sign;
        else {
            int shift = 0;
            uint32_t m = mantissa;
            while (!(m & 1024)) { m <<= 1; ++shift; }
            bits = sign | ((uint32_t) (113 - shift) << 23) | ((m & 1023) << 13);
        }
    } else if (exponent == 31) bits = sign | 0x7f800000u | (mantissa << 13);
    else bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// The largest relative error of a value, a value below the root mean square of `want` measured against that instead (so
// a value near zero is not held to its own size).
double worst(const std::vector<float>& got, const std::vector<double>& want) {
    double squares = 0, error = 0;
    for (double w : want) squares += w * w;
    const double rms = std::max(1e-30, std::sqrt(squares / (double) want.size()));
    for (size_t i = 0; i < want.size(); ++i) error = std::max(error, std::fabs((double) got[i] - want[i]) / std::max(std::fabs(want[i]), rms));
    return error;
}

void report(const char* what, double error, double limit) {
    const bool ok = error <= limit && std::isfinite(error);
    std::printf("%-58s %s  worst %.3g (limit %.1g)\n", what, ok ? "ok" : "FAIL", error, limit);
    failures += !ok;
}

void report_same(const char* what, const std::vector<float>& a, const std::vector<float>& b) {
    const bool ok = a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    std::printf("%-58s %s\n", what, ok ? "ok" : "FAIL");
    failures += !ok;
}

template <class Fn> void bench(const char* what, Fn&& call) {
    call();
    cudaDeviceSynchronize();
    const int runs = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < runs; ++i) call();
    cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / runs;
    std::printf("  bench %-50s %.3f ms\n", what, ms);
}

constexpr int kEmbd = 8192;

void test_gate_and_relu() {
    const int T = 5, n = kEmbd;
    const auto branch = randn((size_t) T * n), x = randn((size_t) T * n), scale = randn(n);
    float *d_branch = dev(branch), *d_x = dev(x), *d_scale = dev(scale), *d_out = dev_empty<float>((size_t) T * n);
    gate_add(d_branch, d_x, d_scale, T, n, d_out, nullptr);
    std::vector<double> want((size_t) T * n);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < n; ++i) want[(size_t) t * n + i] = (double) branch[(size_t) t * n + i] + (double) scale[i] * x[(size_t) t * n + i];
    report("gate_add", worst(host(d_out, (size_t) T * n), want), 1e-6);

    add_rows(d_branch, d_x, (int64_t) T * n, d_out, nullptr);
    for (size_t i = 0; i < want.size(); ++i) want[i] = (double) branch[i] + x[i];
    report("add_rows", worst(host(d_out, (size_t) T * n), want), 1e-6);

    relu_squared(d_x, (int64_t) T * n, d_out, nullptr);
    for (size_t i = 0; i < want.size(); ++i) want[i] = x[i] > 0 ? (double) x[i] * x[i] : 0.0;
    report("relu_squared", worst(host(d_out, (size_t) T * n), want), 1e-6);
    relu_squared(d_x, (int64_t) T * n, d_x, nullptr);
    report_same("relu_squared in place", host(d_x, (size_t) T * n), host(d_out, (size_t) T * n));
    bench("gate_add, 5 rows of 8192", [&] { gate_add(d_branch, d_x, d_scale, T, n, d_out, nullptr); });
    for (float* p : {d_branch, d_x, d_scale, d_out}) cudaFree(p);
}

void test_routed() {
    const int T = 6, K = 8, n = kEmbd, n_ff = 4096, experts = 256, pairs = T * K;
    std::vector<int32_t> ids((size_t) pairs), pair_of((size_t) pairs), pair_expert((size_t) pairs);
    std::vector<int> order((size_t) pairs);
    for (int i = 0; i < pairs; ++i) order[(size_t) i] = i;
    std::shuffle(order.begin(), order.end(), rng);   // any pair order: the sum must follow the row's own k order
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            ids[(size_t) t * K + k] = (t * 37 + k * 29) % experts;
            pair_of[(size_t) t * K + k] = order[(size_t) t * K + k];
            pair_expert[(size_t) order[(size_t) t * K + k]] = ids[(size_t) t * K + k];
        }
    const auto u = randn((size_t) pairs * n_ff), weights = randn((size_t) pairs), d = randn((size_t) pairs * n, 3.f);
    auto scales = randn((size_t) experts * 2);
    const auto norm_scales = randn((size_t) experts * n);
    float *d_u = dev(u), *d_scales = dev(scales), *d_h = dev_empty<float>((size_t) pairs * n_ff);
    int32_t* d_pair_expert = dev(pair_expert);
    routed_relu_squared(d_u, d_pair_expert, d_scales, pairs, n_ff, d_h, nullptr);
    std::vector<double> want_h((size_t) pairs * n_ff);
    for (int p = 0; p < pairs; ++p)
        for (int j = 0; j < n_ff; ++j) {
            const double s_up = scales[2 * (size_t) pair_expert[(size_t) p]], s_down = scales[2 * (size_t) pair_expert[(size_t) p] + 1];
            const double r = std::max(0.0, s_up * u[(size_t) p * n_ff + j]);
            want_h[(size_t) p * n_ff + j] = r * r * s_down;
        }
    report("routed_relu_squared", worst(host(d_h, (size_t) pairs * n_ff), want_h), 1e-6);

    const float eps = 1e-12f;
    float *d_d = dev(d), *d_weights = dev(weights), *d_norm = dev(norm_scales), *d_out = dev_empty<float>((size_t) T * n);
    int32_t *d_pair_of = dev(pair_of), *d_ids = dev(ids);
    routed_combine(d_d, d_pair_of, d_ids, d_weights, d_norm, T, K, n, eps, d_out, nullptr);
    std::vector<double> want((size_t) T * n, 0.0);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const float* row = d.data() + (size_t) pair_of[(size_t) t * K + k] * n;
            double squares = 0;
            for (int i = 0; i < n; ++i) squares += (double) row[i] * row[i];
            const double gain = weights[(size_t) t * K + k] / std::sqrt(squares / n + eps);
            for (int i = 0; i < n; ++i) want[(size_t) t * n + i] += row[i] * gain * norm_scales[(size_t) ids[(size_t) t * K + k] * n + i];
        }
    const auto all = host(d_out, (size_t) T * n);
    report("routed_combine", worst(all, want), 2e-5);
    // a row alone gives the bits it gives among others
    routed_combine(d_d, d_pair_of + 3 * K, d_ids + 3 * K, d_weights + 3 * K, d_norm, 1, K, n, eps, d_out, nullptr);
    report_same("routed_combine: row 3 alone", host(d_out, (size_t) n), std::vector<float>(all.begin() + 3 * n, all.begin() + 4 * n));
    bench("routed_combine, 6 rows x 8 experts of 8192", [&] { routed_combine(d_d, d_pair_of, d_ids, d_weights, d_norm, T, K, n, eps, d_out, nullptr); });
    for (float* p : {d_u, d_scales, d_h, d_d, d_weights, d_norm, d_out}) cudaFree(p);
    for (int32_t* p : {d_pair_expert, d_pair_of, d_ids}) cudaFree(p);
}

// `positions` rows prepared in two calls and mixed in one and in several: the caches and queries against a double
// reference, the mix against a double reference over the caches as stored, and the rows' bits against a split call.
void test_attention(bool window_layer) {
    AttnArgs a;
    a.rope = window_layer;
    a.window = window_layer ? 512 : 0;
    const int positions = 700, split = 300, hd = a.head_dim, width = qkv_width(a), cell = cell_width(a);
    const auto qkv = randn((size_t) positions * width);
    auto q_norm = randn(hd), k_norm = randn(hd);
    for (int d = 0; d < hd; ++d) { q_norm[(size_t) d] = 2.f + 0.3f * q_norm[(size_t) d]; k_norm[(size_t) d] = 2.f + 0.3f * k_norm[(size_t) d]; }
    float *d_qkv = dev(qkv), *d_qn = dev(q_norm), *d_kn = dev(k_norm), *d_q = dev_empty<float>((size_t) positions * kEmbd);
    uint16_t *d_k = dev_empty<uint16_t>((size_t) positions * cell), *d_v = dev_empty<uint16_t>((size_t) positions * cell);
    attn_prepare(d_qkv, d_qn, d_kn, a, 0, split, d_q, d_k, d_v, nullptr);
    attn_prepare(d_qkv + (size_t) split * width, d_qn, d_kn, a, split, positions - split, d_q + (size_t) split * kEmbd, d_k, d_v, nullptr);

    // the reference's normed (and rotated) heads
    auto normed_head = [&](int t, int slot, const std::vector<float>& gain, std::vector<double>& out) {
        const float* src = qkv.data() + (size_t) t * width + (size_t) slot * hd;
        double squares = 0;
        for (int d = 0; d < hd; ++d) squares += (double) src[d] * src[d];
        const double r = 1.0 / std::sqrt(squares / hd + (double) a.eps);
        std::vector<double> y((size_t) hd);
        for (int d = 0; d < hd; ++d) y[(size_t) d] = src[d] * r * gain[(size_t) d];
        out = y;
        if (!a.rope) return;
        for (int i = 0; i < hd / 2; ++i) {
            const double angle = (double) t * std::pow((double) a.rope_base, -(double) (2 * i) / hd), c = std::cos(angle), s = std::sin(angle);
            out[(size_t) 2 * i] = y[(size_t) 2 * i] * c - y[(size_t) 2 * i + 1] * s;
            out[(size_t) 2 * i + 1] = y[(size_t) 2 * i + 1] * c + y[(size_t) 2 * i] * s;
        }
    };
    std::vector<double> want_q((size_t) positions * kEmbd), want_k((size_t) positions * cell), want_v((size_t) positions * cell), head;
    for (int t = 0; t < positions; ++t) {
        for (int h = 0; h < a.heads; ++h) {
            normed_head(t, h, q_norm, head);
            std::copy(head.begin(), head.end(), want_q.begin() + ((size_t) t * a.heads + h) * hd);
        }
        for (int h = 0; h < a.kv_heads; ++h) {
            normed_head(t, a.heads + h, k_norm, head);
            std::copy(head.begin(), head.end(), want_k.begin() + ((size_t) t * a.kv_heads + h) * hd);
            for (int d = 0; d < hd; ++d)
                want_v[((size_t) t * a.kv_heads + h) * hd + d] = qkv[(size_t) t * width + (size_t) (a.heads + a.kv_heads + h) * hd + d];
        }
    }
    const char* kind = window_layer ? "window layer" : "full layer";
    char what[96];
    const auto q = host(d_q, (size_t) positions * kEmbd);
    std::vector<float> keys((size_t) positions * cell), values((size_t) positions * cell);
    const auto raw_k = host(d_k, (size_t) positions * cell), raw_v = host(d_v, (size_t) positions * cell);
    for (size_t i = 0; i < keys.size(); ++i) { keys[i] = half_to_float(raw_k[i]); values[i] = half_to_float(raw_v[i]); }
    std::snprintf(what, sizeof what, "attn_prepare queries, %s", kind);
    report(what, worst(q, want_q), 2e-5);
    std::snprintf(what, sizeof what, "attn_prepare keys (fp16 cells), %s", kind);
    report(what, worst(keys, want_k), 6e-4);
    std::snprintf(what, sizeof what, "attn_prepare values (fp16 cells), %s", kind);
    report(what, worst(values, want_v), 6e-4);

    // rows [first, positions) in one call
    const int first = 400, rows = positions - first;
    float* d_scores = dev_empty<float>(attn_scores_floats(a, rows, positions - 1));
    float* d_out = dev_empty<float>((size_t) rows * kEmbd);
    attn_mix(d_q + (size_t) first * kEmbd, d_k, d_v, a, first, rows, d_scores, d_out, nullptr);
    const auto out = host(d_out, (size_t) rows * kEmbd);
    std::vector<double> want((size_t) rows * kEmbd);
    const int group = a.heads / a.kv_heads;
    for (int r = 0; r < rows; ++r) {
        const int pos = first + r, lo = a.window > 0 && pos >= a.window ? pos - a.window + 1 : 0, span = pos - lo + 1;
        for (int h = 0; h < a.heads; ++h) {
            std::vector<double> score((size_t) span);
            double top = -1e300, sum = 0;
            for (int j = 0; j < span; ++j) {
                double dot = 0;
                for (int d = 0; d < hd; ++d) dot += (double) q[((size_t) pos * a.heads + h) * hd + d] * keys[((size_t) (lo + j) * a.kv_heads + h / group) * hd + d];
                score[(size_t) j] = dot * a.scale;
                top = std::max(top, score[(size_t) j]);
            }
            for (double& s : score) { s = std::exp(s - top); sum += s; }
            for (int d = 0; d < hd; ++d) {
                double acc = 0;
                for (int j = 0; j < span; ++j) acc += score[(size_t) j] / sum * values[((size_t) (lo + j) * a.kv_heads + h / group) * hd + d];
                want[((size_t) r * a.heads + h) * hd + d] = acc;
            }
        }
    }
    std::snprintf(what, sizeof what, "attn_mix, %s, rows 400..699", kind);
    report(what, worst(out, want), 1e-4);

    // the same rows one at a time and in uneven steps
    std::vector<float> stepped;
    for (int r0 = 0; r0 < rows;) {
        const int n = std::min(rows - r0, 1 + (r0 * 7) % 37);
        attn_mix(d_q + (size_t) (first + r0) * kEmbd, d_k, d_v, a, first + r0, n, d_scores, d_out, nullptr);
        const auto part = host(d_out, (size_t) n * kEmbd);
        stepped.insert(stepped.end(), part.begin(), part.end());
        r0 += n;
    }
    std::snprintf(what, sizeof what, "attn_mix, %s: rows in other steps, same bits", kind);
    report_same(what, stepped, out);

    std::snprintf(what, sizeof what, "attn_prepare, 1 row, %s", kind);
    bench(what, [&] { attn_prepare(d_qkv, d_qn, d_kn, a, positions - 1, 1, d_q, d_k, d_v, nullptr); });
    std::snprintf(what, sizeof what, "attn_mix, 1 row at position 699, %s", kind);
    bench(what, [&] { attn_mix(d_q, d_k, d_v, a, positions - 1, 1, d_scores, d_out, nullptr); });
    std::snprintf(what, sizeof what, "attn_mix, 300 rows from position 400, %s", kind);
    bench(what, [&] { attn_mix(d_q, d_k, d_v, a, first, rows, d_scores, d_out, nullptr); });
    for (float* p : {d_qkv, d_qn, d_kn, d_q, d_scores, d_out}) cudaFree(p);
    cudaFree(d_k);
    cudaFree(d_v);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    test_gate_and_relu();
    test_routed();
    test_attention(true);
    test_attention(false);
    std::printf(failures ? "FAILED\n" : "all ok\n");
    return failures ? 1 : 0;
}
