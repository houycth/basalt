#pragma once

#include "common.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include <atomic>
#include <vector>

namespace basalt::core {

// The CPU tier's cache warm-up.  After layer l's doorbell the parked pool workers score layer l + 1's router on layer
// l's FFN input (the ring's q8_1 rows; the router in 4-bit with one scale per 32 values, a prediction only: half the
// bytes of an 8-bit copy, so the scoring leaves more of the gap to the read), take every token's top k, rank the
// predicted experts only the CPU holds by their summed weight, and read up to max_warm of the likeliest into their
// caches (mixed per-layer formats allowed; each layer's spans are cut by its own blob layout and the pool's L3 groups).
// A duty/misses EWMA per layer gates the warm-up (on/off hysteresis): low CPU demand leaves the memory bus to the real
// misses.  The next batch stops the work; the experts are computed as before.
struct CpuWarm {
    static constexpr int kMaxWarm = 4;
    static constexpr float kDutyOn = 0.26f;
    static constexpr float kDutyOff = 0.20f;
    static constexpr float kMinMisses = 0.5f;
    static constexpr float kEmaAlpha = 0.25f;
    struct Span { const uint8_t* p; uint32_t n; };

    std::vector<uint8_t> rq;  ///< [n_layers][n_expert][n_embd / 2]: per 32 values, value i in the low nibble of byte i
                              ///< and value i + 16 in its high nibble, each the code plus 8
    std::vector<float> rs;    ///< [n_layers][n_expert][n_embd / 32]
    int n_expert = 0, n_embd = 0, k = 0;
    std::vector<basalt::kernels::cpu::NativeFmt> fmts;   ///< [n_layers] per-layer expert blob layout
    ExpertSource* src = nullptr;
    basalt::kernels::cpu::ExpertPool* pool = nullptr;
    int n_groups = 1;
    // per-layer demand EWMA and hysteresis gate; thresholds are read once from the --exp flags at construction
    std::vector<float> layer_duty;      ///< [n_layers] EWMA of pool / (wait + pool)
    std::vector<float> layer_misses;    ///< [n_layers] EWMA of distinct CPU-only routed experts
    std::vector<uint8_t> layer_warm_on; ///< [n_layers] gate for warming this layer
    float duty_on = kDutyOn, duty_off = kDutyOff, min_misses = kMinMisses;
    int warm_cap = 2;                   ///< cpu_warm_max clamped to 0..kMaxWarm
    // the job in flight
    int layer = 0, n_tok = 0;
    int max_warm = 2;                   ///< experts this job may warm (1..warm_cap; 0: none)
    const uint8_t* xq = nullptr;                      ///< the ring's q8_1 rows, tokens back to back
    const int32_t* res0 = nullptr, *res1 = nullptr;   ///< the layer's CUDA0 / peer residency (res1 may be null)
    const int32_t* xres[basalt::kernels::kDmMaxX] = {};
    int n_xres = 0;
    std::vector<float> logits;                        ///< [kVerifyDmMaxRows][n_expert]
    alignas(64) std::atomic<int> arrive{0};
    alignas(64) std::atomic<int> ready{0};
    std::vector<Span> spans[basalt::kernels::cpu::ExpertPool::kMaxGroups];
    struct alignas(64) GroupNext { std::atomic<int> i{0}; };
    GroupNext next_span[basalt::kernels::cpu::ExpertPool::kMaxGroups];
    // the last selection (written before ready.store(1, release); read by the host once the workers are stopped)
    int picked_layer = -1, picked_n = 0;
    int picked_ids[kMaxWarm] = {};
    std::atomic<uint64_t> sink{0};
    // --wait-stats counters (relaxed): warm jobs started, experts picked, picked experts the next layer's CPU ids
    // actually routed (prediction hits), span bytes claimed by workers, layer-windows skipped by the duty gate
    std::atomic<uint64_t> jobs{0}, picks{0}, hit_picks{0}, bytes_claimed{0}, gate_off_layers{0};
};

namespace verify_detail {
struct WarmGateUpdate { float duty; float misses; bool on; };
/// One layer's demand EWMA and hysteresis gate: the previous duty/misses and gate, this window's sample duty
/// (pool_ms / (wait_ms + pool_ms)) and distinct CPU-only routed expert count, the layer's thresholds and alpha.
/// Pure (no globals): on stays on until duty < duty_off or misses < min_misses; turns on at duty >= duty_on and
/// misses >= min_misses.
WarmGateUpdate warm_gate_update(float duty, float misses, bool warm_on, float sample_duty, float sample_misses,
                                float duty_on, float duty_off, float min_misses, float alpha = CpuWarm::kEmaAlpha);
void warm_select(CpuWarm& c);
void warm_job(void* ctx, int w, int W, const std::atomic<bool>& stop);
bool router_codes(const WeightTable& wt, const ModelGeometry& g, std::vector<int8_t>* q8, std::vector<float>* s8,
                  std::vector<uint8_t>* q4, std::vector<float>* s4);
bool warm_router(const std::vector<int8_t>& q, const std::vector<float>& sc, int8_t** rq, float** rs);
}

}  // namespace basalt::core
