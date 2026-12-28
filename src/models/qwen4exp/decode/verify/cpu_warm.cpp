#include "basalt/core/device_copy.hpp"
#include "cpu_warm.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/kernels/cpu/neon.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>
#if defined(BASALT_ARCH_X86)
#include <immintrin.h>
#endif

namespace basalt::core::verify_detail {

WarmGateUpdate warm_gate_update(float duty, float misses, bool warm_on, float sample_duty, float sample_misses,
                                float duty_on, float duty_off, float min_misses, float alpha) {
    const float nd = duty * (1.0f - alpha) + sample_duty * alpha;
    const float nm = misses * (1.0f - alpha) + sample_misses * alpha;
    bool on = warm_on;
    if (on && (nd < duty_off || nm < min_misses)) on = false;
    else if (!on && (nd >= duty_on && nm >= min_misses)) on = true;
    return {nd, nm, on};
}

#if defined(BASALT_ARCH_X86)
// layer `c.layer`'s router rows [e0, e1) on the job's tokens
BASALT_TARGET_AVX2_FMA_F16C void warm_logits(CpuWarm& c, int e0, int e1, const std::atomic<bool>& stop) {
    const int NB = c.n_embd / 32, pt = c.n_tok;
    const uint8_t* R = c.rq.data() + (size_t) c.layer * c.n_expert * (c.n_embd / 2);
    const float* S = c.rs.data() + (size_t) c.layer * c.n_expert * NB;
    const __m128i lo4 = _mm_set1_epi8(0x0f), off = _mm_set1_epi8(8);
    constexpr int kTile = 8;
    for (int e = e0; e < e1; ++e) {
        if (stop.load(std::memory_order_relaxed)) return;
        const uint8_t* row = R + (size_t) e * (c.n_embd / 2);
        for (int t0 = 0; t0 < pt; t0 += kTile) {
            const int nt = std::min(kTile, pt - t0);
            __m256 acc[kTile];
            for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
            for (int b = 0; b < NB; ++b) {
                if ((b & 15) == 0 && stop.load(std::memory_order_relaxed)) return;   // stop check every 16 blocks
                const __m128i q = _mm_loadu_si128((const __m128i*) (row + b * 16));
                const __m128i ql = _mm_sub_epi8(_mm_and_si128(q, lo4), off);
                const __m128i qh = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), lo4), off);
                const __m256i wl = _mm256_cvtepi8_epi16(ql);
                const __m256i wh = _mm256_cvtepi8_epi16(qh);
                const float sw = S[(size_t) e * NB + b];
                for (int t = 0; t < nt; ++t) {
                    const uint8_t* blk = c.xq + ((size_t) (t0 + t) * NB + b) * 36;   // block_q8_1: half d, half s, 32 x int8
                    uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    const __m256i x = _mm256_loadu_si256((const __m256i*) (blk + 4));
                    const __m256i p = _mm256_add_epi32(_mm256_madd_epi16(wl, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x))),
                                                       _mm256_madd_epi16(wh, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x, 1))));
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(sw * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(dh)))), acc[t]);
                }
            }
            for (int t = 0; t < nt; ++t) {
                __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
                v = _mm_add_ps(v, _mm_movehl_ps(v, v));
                v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
                c.logits[(size_t) (t0 + t) * c.n_expert + e] = _mm_cvtss_f32(v);
            }
        }
    }
}
#else
// layer `c.layer`'s router rows [e0, e1) on the job's tokens
void warm_logits(CpuWarm& c, int e0, int e1, const std::atomic<bool>& stop) {
    const int NB = c.n_embd / 32, pt = c.n_tok;
    const uint8_t* R = c.rq.data() + (size_t) c.layer * c.n_expert * (c.n_embd / 2);
    const float* S = c.rs.data() + (size_t) c.layer * c.n_expert * NB;
    float out[basalt::kernels::kVerifyDmMaxRows];
    for (int e = e0; e < e1; ++e) {
        if (stop.load(std::memory_order_relaxed)) return;
        for (int t0 = 0; t0 < pt; t0 += basalt::kernels::cpu::MAXT) {   // (the dot takes MAXT tokens)
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::kernels::cpu::router_q4_dot_neon(R + (size_t) e * (c.n_embd / 2), S + (size_t) e * NB, NB,
                                                     c.xq + (size_t) t0 * NB * 36, std::min(pt - t0, basalt::kernels::cpu::MAXT), out + t0);
        }
        for (int t = 0; t < pt; ++t) c.logits[(size_t) t * c.n_expert + e] = out[t];
    }
}
#endif

// every token's top k (softmax weights over them), summed per predicted expert only the CPU holds; queue up to
// kMaxWarm likeliest blobs sliced by L3 group in compute order (gate, up, down) so each CCX warms the rows it computes
void warm_select(CpuWarm& c) {
    const int G = std::clamp(c.n_groups, 1, basalt::kernels::cpu::ExpertPool::kMaxGroups);
    for (int gg = 0; gg < basalt::kernels::cpu::ExpertPool::kMaxGroups; ++gg) {
        c.spans[gg].clear();
        c.next_span[gg].i.store(0, std::memory_order_relaxed);
    }
    c.picked_n = 0;
    c.picked_layer = c.layer;
    const int NE = c.n_expert, K = std::min(c.k, 16);
    if (c.src == nullptr || c.res0 == nullptr || NE <= 0 || NE > 512 ||
        c.layer < 0 || (size_t) c.layer >= c.fmts.size())
        return;
    float score[512] = {};
    for (int t = 0; t < c.n_tok; ++t) {
        const float* lg = c.logits.data() + (size_t) t * NE;
        int top[16];
        float val[16];
        int m = 0;
        for (int e = 0; e < NE; ++e) {
            const float v = lg[e];
            if (m == K && v <= val[K - 1]) continue;
            int j = m < K ? m++ : K - 1;
            while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; top[j] = top[j - 1]; --j; }
            val[j] = v;
            top[j] = e;
        }
        float w[16], sum = 0.0f;
        for (int j = 0; j < m; ++j) sum += (w[j] = std::exp(val[j] - val[0]));
        for (int j = 0; j < m; ++j) {
            const int e = top[j];
            bool on_gpu = c.res0[e] >= 0 || (c.res1 != nullptr && c.res1[e] >= 0);
            for (int q = 0; !on_gpu && q < c.n_xres; ++q)
                on_gpu = c.xres[q] != nullptr && c.xres[q][e] >= 0;
            if (on_gpu) continue;
            score[e] += w[j] / sum;
        }
    }
    const int limit = std::clamp(c.max_warm, 0, CpuWarm::kMaxWarm);
    if (limit == 0) return;
    struct Pick { float score; int e; };
    Pick picks[CpuWarm::kMaxWarm];
    int np = 0;
    for (int e = 0; e < NE; ++e) {
        const float s = score[e];
        if (s <= 0.0f) continue;
        if (np == limit && s <= picks[np - 1].score) continue;
        int j = np < limit ? np++ : limit - 1;
        while (j > 0 && picks[j - 1].score < s) { picks[j] = picks[j - 1]; --j; }
        picks[j] = {s, e};
    }
    // Check resident_blob only for ranked candidates; refill from the next scores when a picked expert is not resident.
    const uint8_t* blobs[CpuWarm::kMaxWarm];
    int picked_e[CpuWarm::kMaxWarm];
    int nb = 0;
    uint8_t used[512] = {};
    for (int attempt = 0; attempt < CpuWarm::kMaxWarm; ++attempt) {
        for (int i = 0; i < np && nb < limit; ++i) {
            if (used[picks[i].e]) continue;
            used[picks[i].e] = 1;
            const uint8_t* b = c.src->resident_blob(c.layer, picks[i].e);
            if (b != nullptr) { picked_e[nb] = picks[i].e; blobs[nb++] = b; }
        }
        if (nb >= limit || np == 0) break;
        np = 0;
        for (int e = 0; e < NE; ++e) {
            const float s = score[e];
            if (s <= 0.0f || used[e]) continue;
            if (np == limit && s <= picks[np - 1].score) continue;
            int j = np < limit ? np++ : limit - 1;
            while (j > 0 && picks[j - 1].score < s) { picks[j] = picks[j - 1]; --j; }
            picks[j] = {s, e};
        }
    }
    if (nb == 0) return;
    c.picked_n = nb;
    for (int i = 0; i < nb; ++i) c.picked_ids[i] = picked_e[i];
    c.picks.fetch_add((uint64_t) nb, std::memory_order_relaxed);
    constexpr uint32_t kChunk = 64u << 10;
    const auto& f = c.fmts[(size_t) c.layer];
    auto add = [&](int g, const uint8_t* p, size_t len) {
        for (size_t o = 0; o < len; o += kChunk)
            c.spans[g].push_back({p + o, (uint32_t) std::min<size_t>(kChunk, len - o)});
    };
    // NVFP4's 16-byte tail scales (f.tail, the blob's last bytes) lie past the down rows and are not in these spans:
    // they are tiny and the compute reads them with the rows anyway (EXL3's tail vectors likewise).
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = blobs[i];
        for (int g = 0; g < G; ++g) {
            int flo = 0, fhi = 0, dlo = 0, dhi = 0;
            basalt::kernels::cpu::ExpertPool::group_rows(g, G, (int) f.n_ff, flo, fhi);
            basalt::kernels::cpu::ExpertPool::group_rows(g, G, (int) f.n_embd, dlo, dhi);
            // a gateless layer (relu2_cap > 0) holds only the up rows at the blob's start: no separate gate rows
            // (the same guard as ExpertPool::warm_expert in pool_groups.cpp)
            if (f.relu2_cap <= 0.f) add(g, b + (size_t) flo * f.gu_row, (size_t) (fhi - flo) * f.gu_row);
            add(g, b + f.up_off + (size_t) flo * f.up_row, (size_t) (fhi - flo) * f.up_row);
            add(g, b + f.down_off + (size_t) dlo * f.d_row, (size_t) (dhi - dlo) * f.d_row);
        }
    }
}

// 2 W jobs: jobs 0..W-1 each score a slice of the router, and the last to finish picks the experts and builds each
// L3 group's spans; jobs W..2W-1 claim spans from their own group's list and stream them into L3.  The pool hands
// out jobs in index order, so a read job is claimed only after every slice job is, and a slice job never waits.
void warm_job(void* ctx, int j, int W, const std::atomic<bool>& stop) {
    CpuWarm& c = *(CpuWarm*) ctx;
    if (j < W) {
        warm_logits(c, c.n_expert * j / W, c.n_expert * (j + 1) / W, stop);
        if (c.arrive.fetch_add(1, std::memory_order_acq_rel) + 1 == W) {
            if (!stop.load(std::memory_order_relaxed)) warm_select(c);
            c.ready.store(1, std::memory_order_release);
        }
        return;
    }
    while (c.ready.load(std::memory_order_acquire) == 0) {
        if (stop.load(std::memory_order_relaxed)) return;
        basalt::platform::cpu_relax();
    }
    const int G = std::clamp(c.n_groups, 1, basalt::kernels::cpu::ExpertPool::kMaxGroups);
    const int g = (G > 1 && c.pool != nullptr) ? std::clamp(c.pool->group_here(), 0, G - 1) : 0;
    const auto& sp = c.spans[g];
    if (sp.empty()) return;
    uint64_t x = 0;
    for (;;) {
        const int si = c.next_span[g].i.fetch_add(1, std::memory_order_relaxed);
        if (si >= (int) sp.size()) break;
        const uint8_t* p = sp[(size_t) si].p;
        const uint32_t n = sp[(size_t) si].n;
        c.bytes_claimed.fetch_add((uint64_t) n, std::memory_order_relaxed);
        for (uint32_t o = 0; o < n; o += 4096) {
            if (stop.load(std::memory_order_relaxed)) {
                if (x == 0x9e3779b97f4a7c15ull) c.sink.fetch_add(x, std::memory_order_relaxed);
                return;
            }
            const uint32_t end = std::min(n, o + 4096u);
            for (uint32_t q = o; q < end; q += 64) x += *(const volatile uint8_t*) (p + q);
        }
    }
    if (x == 0x9e3779b97f4a7c15ull) c.sink.fetch_add(x, std::memory_order_relaxed);   // keeps the loads
}

// Every layer's BF16 router [n_expert x n_embd] with one scale per 32 values, read once: as int8 codes for the peer's
// warm-up (`q8`, `s8`) and as 4-bit codes in CpuWarm's layout for the CPU pool's (`q4`, `s4`); either may be null.  A
// prediction only.  False when a layer's router is not such a table.
bool router_codes(const WeightTable& wt, const ModelGeometry& g, std::vector<int8_t>* q8, std::vector<float>* s8,
                  std::vector<uint8_t>* q4, std::vector<float>* s4) {
    const int64_t N = g.n_embd, NE = g.n_expert, L = g.n_layers, NB = N / 32;
    if (NE > basalt::kernels::kDmPredExperts || N % 32 != 0) return false;
    std::vector<uint16_t> src((size_t) (NE * N));
    if (q8 != nullptr) {
        q8->assign((size_t) (L * NE * N), 0);
        s8->assign((size_t) (L * NE * NB), 0.0f);
    }
    if (q4 != nullptr) {
        q4->assign((size_t) (L * NE * N / 2), 0);
        s4->assign((size_t) (L * NE * NB), 0.0f);
    }
    for (int64_t l = 0; l < L; ++l) {
        const WeightRef* w = LayerView(wt, l).get("ffn_gate_inp.weight");
        if (w == nullptr || w->bytes != (uint64_t) (NE * N * 2)) return false;
        if (basalt::core::device_copy(src.data(), w->data, (size_t) w->bytes, cudaMemcpyDefault) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        for (int64_t r = 0; r < NE; ++r)
            for (int64_t b = 0; b < NB; ++b) {
                float v[32], amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const uint32_t u = (uint32_t) src[(size_t) (r * N + b * 32 + i)] << 16;
                    std::memcpy(&v[i], &u, 4);
                    amax = std::max(amax, std::fabs(v[i]));
                }
                const size_t blk = (size_t) ((l * NE + r) * NB + b);
                if (q8 != nullptr) {
                    const float d = amax / 127.0f;
                    (*s8)[blk] = d;
                    for (int i = 0; i < 32; ++i)
                        (*q8)[blk * 32 + (size_t) i] = (int8_t) (d > 0.0f ? std::lrintf(v[i] / d) : 0);
                }
                if (q4 != nullptr) {   // value i in the low nibble of byte i, value i + 16 in its high nibble, code + 8
                    const float d = amax / 7.0f;
                    (*s4)[blk] = d;
                    uint8_t* out = q4->data() + blk * 16;
                    for (int i = 0; i < 16; ++i) {
                        const long c0 = d > 0.0f ? std::lrintf(v[i] / d) : 0, c1 = d > 0.0f ? std::lrintf(v[i + 16] / d) : 0;
                        out[i] = (uint8_t) ((std::clamp<long>(c0, -7, 7) + 8) | ((std::clamp<long>(c1, -7, 7) + 8) << 4));
                    }
                }
            }
    }
    return true;
}

// The peer warm-up's predictor rows (router_codes' int8 ones) on the current device.
bool warm_router(const std::vector<int8_t>& q, const std::vector<float>& sc, int8_t** rq, float** rs) {
    if (cudaMalloc((void**) rq, q.size()) != cudaSuccess || cudaMalloc((void**) rs, sc.size() * 4) != cudaSuccess ||
        basalt::core::device_copy(*rq, q.data(), q.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(*rs, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        if (*rq) cudaFree(*rq);
        if (*rs) cudaFree(*rs);
        *rq = nullptr;
        *rs = nullptr;
        return false;
    }
    return true;
}

}  // namespace basalt::core::verify_detail
