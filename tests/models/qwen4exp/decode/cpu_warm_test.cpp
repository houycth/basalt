// tests/models/qwen4exp/decode/cpu_warm_test.cpp - unit test for CpuWarm selection, GPU/peer filtering, mixed layer
// formats, L3-group span partitioning, the gateless guard, max_warm truncation and the duty hysteresis gate.
// A3B geometry (n_embd 2048 x n_ff 512), host only.
#include "cpu_warm.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using basalt::core::CpuWarm;
using basalt::core::ExpertSource;
using basalt::core::verify_detail::warm_gate_update;
using basalt::core::verify_detail::warm_job;
using basalt::core::verify_detail::warm_select;
namespace cpu = basalt::kernels::cpu;

struct MockSource final : ExpertSource {
    std::map<std::pair<int64_t, int64_t>, std::vector<uint8_t>> blobs;
    const uint8_t* blob(int64_t l, int64_t e) override { return resident_blob(l, e); }
    const uint8_t* resident_blob(int64_t l, int64_t e) const override {
        auto it = blobs.find({l, e});
        return it == blobs.end() ? nullptr : it->second.data();
    }
    int64_t reads() const override { return 0; }
};

bool check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "cpu_warm_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

bool blob_covered_exactly(const uint8_t* base, const cpu::NativeFmt& f, const CpuWarm& cw, int G) {
    std::vector<uint8_t> cover(f.bytes, 0);
    for (int g = 0; g < G; ++g) {
        for (const auto& sp : cw.spans[g]) {
            if (sp.p < base || sp.p + sp.n > base + f.bytes) continue;
            const size_t off = (size_t) (sp.p - base);
            for (size_t i = 0; i < sp.n; ++i) {
                if (cover[off + i] != 0) return false;
                cover[off + i] = 1;
            }
        }
    }
    // Every byte of gate, up, and down rows must be covered exactly once.
    const size_t gu_end = f.gu_row * (size_t) f.n_ff;
    const size_t up_end = f.up_off + f.up_row * (size_t) f.n_ff;
    const size_t d_end = f.down_off + f.d_row * (size_t) f.n_embd;
    for (size_t i = 0; i < gu_end; ++i) if (!cover[i]) return false;
    for (size_t i = f.up_off; i < up_end; ++i) if (!cover[i]) return false;
    for (size_t i = f.down_off; i < d_end; ++i) if (!cover[i]) return false;
    return true;
}

// A gateless layer (relu2_cap > 0): only up rows (at the blob's start) and down rows are read; the gate region of a
// plain layout must not be warmed a second time.
bool gateless_covered_exactly(const uint8_t* base, const cpu::NativeFmt& f, const CpuWarm& cw, int G) {
    std::vector<uint8_t> cover(f.bytes, 0);
    for (int g = 0; g < G; ++g) {
        for (const auto& sp : cw.spans[g]) {
            if (sp.p < base || sp.p + sp.n > base + f.bytes) return false;
            const size_t off = (size_t) (sp.p - base);
            for (size_t i = 0; i < sp.n; ++i) {
                if (cover[off + i] != 0) return false;
                cover[off + i] = 1;
            }
        }
    }
    const size_t up_end = f.up_off + f.up_row * (size_t) f.n_ff;
    if (f.up_off != 0 || f.down_off != up_end) return false;
    const size_t d_end = f.down_off + f.d_row * (size_t) f.n_embd;
    for (size_t i = 0; i < up_end; ++i) if (!cover[i]) return false;
    for (size_t i = f.down_off; i < d_end; ++i) if (!cover[i]) return false;
    for (size_t i = up_end; i < f.down_off; ++i) if (cover[i]) return false;
    return true;
}

}  // namespace

int main() {
    cpu::NativeFmt f0, f1;
    std::string err;
    if (!check(cpu::native_fmt(GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, 2048, 512, f0, err), "native_fmt Q6_K/Q8_0 (A3B 2048x512)")) return 1;
    if (!check(cpu::native_fmt(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2048, 512, f1, err), "native_fmt Q8_0/Q8_0 (A3B 2048x512)")) return 1;
    if (!check(f0.bytes != f1.bytes && f0.down_off != f1.down_off, "mixed layer blob sizes differ")) return 1;

    // ---- duty EWMA and hysteresis gate (pure function)
    {
        using W = basalt::core::verify_detail::WarmGateUpdate;
        const float on = CpuWarm::kDutyOn, off = CpuWarm::kDutyOff, mm = CpuWarm::kMinMisses;
        // on and duty falls below off -> off
        W r = warm_gate_update(0.5f, 2.0f, true, 0.05f, 0.0f, on, off, mm, 1.0f);
        if (!check(!r.on && std::fabs(r.duty - 0.05f) < 1e-6f, "gate: duty below off closes")) return 1;
        // off stays off between off and on (hysteresis)
        r = warm_gate_update(0.10f, 2.0f, false, 0.22f, 2.0f, on, off, mm, 1.0f);
        if (!check(!r.on, "gate: off stays off below duty_on")) return 1;
        // off opens at duty >= on and enough misses
        r = warm_gate_update(0.10f, 2.0f, false, 0.30f, 2.0f, on, off, mm, 1.0f);
        if (!check(r.on, "gate: duty above on opens")) return 1;
        // on stays on above off (hysteresis)
        r = warm_gate_update(0.5f, 2.0f, true, 0.22f, 2.0f, on, off, mm, 1.0f);
        if (!check(r.on, "gate: on stays on above duty_off")) return 1;
        // low misses closes an on gate and cannot open an off one
        r = warm_gate_update(0.5f, 2.0f, true, 0.5f, 0.0f, on, off, mm, 1.0f);
        if (!check(!r.on, "gate: low misses closes")) return 1;
        r = warm_gate_update(0.1f, 2.0f, false, 0.5f, 0.0f, on, off, mm, 1.0f);
        if (!check(!r.on, "gate: low misses never opens")) return 1;
        // default alpha 0.25 damps the sample
        r = warm_gate_update(0.5f, 2.0f, true, 0.0f, 2.0f, on, off, mm);
        if (!check(r.on && std::fabs(r.duty - 0.375f) < 1e-6f && std::fabs(r.misses - 2.0f) < 1e-6f,
                   "gate: alpha 0.25 EWMA")) return 1;
    }

    constexpr int NE = 32, K = 8, G = 4;
    MockSource src;
    // Experts 0..9 are candidates with descending logits; 0 on res0, 1 on res1, 2 on xres[0], 3 missing in RAM.
    for (int e : {4, 5, 6, 7, 8, 9}) {
        src.blobs[{0, e}].assign(f0.bytes, (uint8_t) (0x10 + e));
        src.blobs[{1, e}].assign(f1.bytes, (uint8_t) (0x20 + e));
    }
    std::vector<int32_t> res0(NE, -1), res1(NE, -1), xres0(NE, -1);
    res0[0] = 0;
    res1[1] = 0;
    xres0[2] = 0;

    CpuWarm cw;
    cw.n_expert = NE;
    cw.n_embd = 2048;
    cw.k = K;
    cw.fmts = {f0, f1};
    cw.src = &src;
    cw.n_groups = G;
    cw.n_tok = 2;
    cw.res0 = res0.data();
    cw.res1 = res1.data();
    cw.xres[0] = xres0.data();
    cw.n_xres = 1;
    cw.logits.assign((size_t) 2 * NE, -10.0f);
    for (int e = 0; e < 10; ++e) {
        cw.logits[(size_t) e] = 20.0f - (float) e;
        cw.logits[(size_t) NE + (size_t) e] = 20.0f - (float) e;
    }

    // Layer 0 (Q6_K/Q8_0): picks must be {4, 5, 6, 7} (skipping res0=0, res1=1, xres0=2, null=3).
    cw.layer = 0;
    cw.max_warm = CpuWarm::kMaxWarm;
    warm_select(cw);
    const int expected_l0[4] = {4, 5, 6, 7};
    if (!check(cw.picked_layer == 0 && cw.picked_n == 4, "picked record: four experts for layer 0")) return 1;
    for (int e : expected_l0)
        if (!check(blob_covered_exactly(src.blobs[{0, e}].data(), f0, cw, G), "layer 0 expert covered exactly")) return 1;
    for (int g = 0; g < G; ++g) {
        for (const auto& sp : cw.spans[g]) {
            if (!check(sp.n > 0 && sp.n <= (64u << 10), "span chunk bounded by 64 KiB")) return 1;
            bool in_picked = false;
            for (int i = 0; i < 4; ++i) {
                const uint8_t* b = src.blobs[{0, expected_l0[i]}].data();
                if (sp.p >= b && sp.p + sp.n <= b + f0.bytes) in_picked = true;
            }
            if (!check(in_picked, "span belongs only to picked CPU-only resident experts")) return 1;
        }
    }
    // Verify compute order within group 0: first picked expert's gate rows before up rows before down rows.
    {
        const uint8_t* b4 = src.blobs[{0, 4}].data();
        const auto& s0 = cw.spans[0];
        if (!check(s0.size() >= 3 && s0[0].p == b4, "group 0 starts with hottest expert gate rows")) return 1;
        bool saw_up = false, saw_down = false;
        for (const auto& sp : s0) {
            if (sp.p < b4 || sp.p >= b4 + f0.bytes) break;
            const size_t off = (size_t) (sp.p - b4);
            if (off >= f0.down_off) {
                saw_down = true;
            } else if (off >= f0.up_off) {
                if (!check(!saw_down, "up rows come before down rows")) return 1;
                saw_up = true;
            } else {
                if (!check(!saw_up && !saw_down, "gate rows come before up/down rows")) return 1;
            }
        }
        if (!check(saw_up && saw_down, "group 0 spans include up and down rows")) return 1;
    }

    // Layer 1 (different blob size Q8_0/Q8_0): mixed-format per-layer selection works cleanly.
    cw.layer = 1;
    warm_select(cw);
    for (int i = 0; i < 4; ++i)
        if (!check(blob_covered_exactly(src.blobs[{1, expected_l0[i]}].data(), f1, cw, G), "layer 1 Q8_0 expert covered exactly")) return 1;

    // G = 1: one group's spans cover every picked blob's gate/up/down once; the other groups stay empty.
    {
        cw.n_groups = 1;
        cw.layer = 0;
        cw.max_warm = 2;
        warm_select(cw);
        for (int g = 1; g < cpu::ExpertPool::kMaxGroups; ++g)
            if (!check(cw.spans[g].empty(), "G=1 leaves other groups empty")) return 1;
        if (!check(blob_covered_exactly(src.blobs[{0, 4}].data(), f0, cw, 1) &&
                   blob_covered_exactly(src.blobs[{0, 5}].data(), f0, cw, 1),
                   "G=1 covers the two picked experts exactly")) return 1;
        cw.n_groups = G;
    }

    // Exercise warm_job phase 2 streaming and immediate stop handling.
    {
        std::atomic<bool> stop{false};
        cw.layer = 0;
        cw.n_groups = 1;
        cw.max_warm = 2;
        warm_select(cw);
        const uint64_t bytes0 = cw.bytes_claimed.load();
        const uint64_t total = [&] {
            uint64_t n = 0;
            for (const auto& sp : cw.spans[0]) n += sp.n;
            return n;
        }();
        cw.ready.store(1, std::memory_order_release);
        warm_job(&cw, 1, 1, stop);
        if (!check(cw.next_span[0].i.load() >= (int) cw.spans[0].size() && cw.bytes_claimed.load() - bytes0 == total,
                   "warm_job drains and counts group 0 spans")) return 1;
        cw.next_span[0].i.store(0, std::memory_order_relaxed);
        stop.store(true, std::memory_order_release);
        warm_job(&cw, 1, 1, stop);
        stop.store(false, std::memory_order_release);
        cw.n_groups = G;
    }

    // Verify per-job max_warm capping (0, 1, 2 experts).
    auto count_covered = [&](const CpuWarm& c, const cpu::NativeFmt& f, int lay_idx) {
        int cnt = 0;
        for (int e = 4; e < 10; ++e) {
            auto it = src.blobs.find({lay_idx, e});
            if (it == src.blobs.end()) continue;
            const uint8_t* b = it->second.data();
            bool any = false;
            for (int g = 0; g < G && !any; ++g)
                for (const auto& sp : c.spans[g])
                    if (sp.p >= b && sp.p + sp.n <= b + f.bytes) { any = true; break; }
            if (any) ++cnt;
        }
        return cnt;
    };
    cw.layer = 0;
    cw.max_warm = 0;
    warm_select(cw);
    for (int g = 0; g < G; ++g)
        if (!check(cw.spans[g].empty(), "max_warm=0 emits no spans")) return 1;

    cw.max_warm = 1;
    warm_select(cw);
    if (!check(count_covered(cw, f0, 0) == 1 && blob_covered_exactly(src.blobs[{0, 4}].data(), f0, cw, G),
               "max_warm=1 emits only the top CPU expert")) return 1;

    cw.max_warm = 2;
    warm_select(cw);
    if (!check(count_covered(cw, f0, 0) == 2 &&
               blob_covered_exactly(src.blobs[{0, 4}].data(), f0, cw, G) &&
               blob_covered_exactly(src.blobs[{0, 5}].data(), f0, cw, G),
               "max_warm=2 emits only the top two CPU experts")) return 1;

    // Check layer with no resident CPU experts clears spans cleanly.
    cw.max_warm = CpuWarm::kMaxWarm;
    for (int e = 4; e < 10; ++e) res0[(size_t) e] = e;
    warm_select(cw);
    for (int g = 0; g < G; ++g)
        if (!check(cw.spans[g].empty(), "spans cleared when all top experts are on GPUs")) return 1;
    for (int e = 4; e < 10; ++e) res0[(size_t) e] = -1;

    // A gateless layer (relu2_cap > 0) does not read the gate region twice: only its up rows (at offset 0) and down rows.
    {
        cpu::NativeFmt fg = f0;
        cpu::native_fmt_gateless(fg, 7.0f);
        for (int e : {4, 5, 6, 7, 8, 9}) src.blobs[{0, e}].assign(fg.bytes, (uint8_t) (0x30 + e));
        cw.fmts[0] = fg;
        cw.layer = 0;
        cw.n_groups = 1;
        cw.max_warm = 1;
        warm_select(cw);
        if (!check(gateless_covered_exactly(src.blobs[{0, 4}].data(), fg, cw, 1), "gateless layer covers up+down once"))
            return 1;
        cw.fmts[0] = f0;
        cw.n_groups = G;
    }

    std::printf("cpu_warm_test: all checks passed\n");
    return 0;
}
