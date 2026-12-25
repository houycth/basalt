// tests/models/museglimmer/attn_parity.cpp - prompt and decode attention against a CPU reference in double over the same
// queries and fp16 or int8 keys and values: 32 query heads over 2 key/value heads of 128, a sliding-window layer (window 2048, its ring
// of 4128 cells) and a global one, rows that start past the window, the output times sigmoid of the gate. Exits 77
// without a GPU. Cases follow PierpaoloPernici's community port.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

double fp16(float x) { return (double) __half2float(__float2half_rn(x)); }

// One layer: `rows` positions from pos0 over keys [max(0, p - window + 1), p] (window 0: [0, p]), a cache of `cap` cells.
// Check the data exchanged between cards independently of peer access. Decode the two groups
// into separate buffers on this device, then check every BF16 result against the full launch.
void split_groups(const mg::Attn& full, int64_t first, int n, const std::vector<uint16_t>& expected) {
    constexpr int W = mg::kPeerWidth;
    constexpr int64_t step = mg::kv_cell_bytes(mg::KvType::I8, 1, mg::kHeadDim);
    const size_t half = (size_t) n * W;
    const int64_t end = first + n;
    mg::SegKv kv;
    kv.cs = step + 16, kv.vcs = step + 32, kv.cap = end;
    ck(cudaMalloc(&kv.k, kv.cs * end));
    ck(cudaMalloc(&kv.v, kv.vcs * end));
    unsigned* packet;
    float *q, *g;
    uint16_t* out;
    ck(cudaMalloc(&q, half * sizeof(float)));
    ck(cudaMalloc(&g, half * sizeof(float)));
    ck(cudaMalloc(&out, half * sizeof(uint16_t)));
    const size_t words = std::max((size_t) first * mg::kPeerCellWords, (size_t) n * mg::kPeerPacketWords);
    ck(cudaMalloc(&packet, words * sizeof(unsigned)));
    if (first) {
        // Deliberately split the transfer at an odd position.
        const int cut = (int) first / 2 | 1;
        for (int i : {0, cut}) {
            const int count = (i ? (int) first : cut) - i;
            if (count <= 0) continue;
            mg::seed_peer_heads(true, full.kv.c[0], i, count, packet, nullptr);
            mg::seed_peer_heads(false, kv, i, count, packet, nullptr);
        }
    }
    mg::hand_off_heads(full, n, packet, nullptr);
    mg::take_heads(kv, n, full.pos, q, g, packet, nullptr);
    auto a = full;
    a.first_group = true;
    ck(cudaMemset(a.act, 0xff, 2 * half * sizeof(uint16_t)));
    mg::attn_decode(a, n, nullptr);
    auto b = full;
    b.q = q, b.gate = g, b.ld_gate = W, b.sh.n_head = mg::kPeerHeads, b.sh.n_kv = 1;
    b.act = out, b.kv.c[0] = kv;
    mg::attn_decode(b, n, nullptr);
    std::vector<uint16_t> local(2 * half), peer(half);
    ck(cudaMemcpy(local.data(), a.act, 2 * half * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(peer.data(), out, half * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    bool exact = true;
    for (size_t i = 0; i < half; ++i) {
        const size_t at = i / W * 2 * W + i % W;
        exact &= expected[at] == local[at] && expected[at + W] == peer[i] && local[at + W] == 0xffff;
    }
    check(exact, "two INT8 groups match all heads and the local half leaves its neighbor untouched");
    ck(cudaFree(kv.k));
    ck(cudaFree(kv.v));
    ck(cudaFree(packet));
    ck(cudaFree(q));
    ck(cudaFree(g));
    ck(cudaFree(out));
}


void run(const char* name, int window, int64_t cap, int64_t pos0, int rows, double q_std,
         mg::KvType type = mg::KvType::F16, bool decode = false) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    const int64_t keys = pos0 + rows;
    std::mt19937 rng(1234 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * q_std);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    const int64_t cell_bytes = mg::kv_cell_bytes(type, KV, HD);
    // Leave different amounts of padding between K and V cells to catch a copy using the other plane's stride.
    const int64_t ks = cell_bytes + (decode ? 16 : 0), vs = cell_bytes + (decode ? 32 : 0);
    // Keep the values actually stored in the cache for the double reference.
    const auto e4m3_val = [](int b) -> double {
        const int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
        if (e == 15 && m == 7) return 0.0;
        const double mag = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
        return s ? -mag : mag;
    };
    const auto quant_e4m3 = [&](double v) -> int {
        const double av = std::fabs(v);
        int best = 0;
        double bd = 1e30;
        for (int code = 0; code < 128; ++code) {
            const double x = e4m3_val(code);
            if (x > 16.0) continue;
            const double d = std::fabs(x - av);
            if (d < bd) {
                bd = d;
                best = code;
            }
        }
        return best | (v < 0.0 ? 0x80 : 0);
    };
    const double e2m1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    const auto pack = [&](std::vector<float>& x, int64_t stride) {
        std::vector<uint8_t> cache((size_t) (cap * stride), 0);
        for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p) {
            auto* cell = cache.data() + (p % cap) * stride;
            if (type == mg::KvType::F16) {
                for (int i = 0; i < KV * HD; ++i) {
                    const __half v = __float2half_rn(x[(size_t) (p * KV * HD + i)]);
                    std::memcpy(cell + i * 2, &v, 2);
                    x[(size_t) (p * KV * HD + i)] = (float) __half2float(v);
                }
            } else if (type == mg::KvType::I8) {
                for (int i = 0; i < KV * HD; ++i) {
                    const int group = i / mg::kKvGroup;
                    const float scale = (4 + group) / 128.f;
                    const __half sc = __float2half_rn(scale);
                    if (i % mg::kKvGroup == 0 && i < KV * HD)
                        std::memcpy(cell + KV * HD + group * 2, &sc, 2);
                    const int code = std::clamp((int) std::round(x[(size_t) (p * KV * HD + i)] / scale), -127, 127);
                    cell[i] = (uint8_t) code;
                    x[(size_t) (p * KV * HD + i)] = (float) code * scale;
                }
            } else if (type == mg::KvType::F8) {
                for (int i = 0; i < KV * HD; ++i) {
                    const int code = quant_e4m3(x[(size_t) (p * KV * HD + i)]);
                    cell[i] = (uint8_t) code;
                    x[(size_t) (p * KV * HD + i)] = (float) e4m3_val(code);
                }
            } else {   // N4: [n_kv][HD/2] codes, then [n_kv][HD/16] E4M3 scales per 16 channels
                constexpr int kRowB = HD / 2, kScaleAt = KV * kRowB, kScPerHead = HD / 16;
                for (int kh = 0; kh < KV; ++kh)
                    for (int g = 0; g < kScPerHead; ++g) {
                        const int sc_code = ((5 + (int) ((p + kh * 3 + g * 5) % 3)) << 3);
                        cell[kScaleAt + kh * kScPerHead + g] = (uint8_t) sc_code;
                    }
                for (int i = 0; i < KV * HD; ++i) {
                    const int kh = i / HD, c = i % HD, g = c / 16;
                    const int sc_code = cell[kScaleAt + kh * kScPerHead + g];
                    const double sc = e4m3_val(sc_code);
                    const int nib = (int) ((p * 13 + i * 7 + kh * 5) & 15);
                    uint8_t& byte = cell[kh * kRowB + c / 2];
                    if (c & 1) byte = (uint8_t) ((byte & 0x0f) | (nib << 4));
                    else byte = (uint8_t) ((byte & 0xf0) | nib);
                    x[(size_t) (p * KV * HD + i)] = (float) ((nib & 8 ? -1.0 : 1.0) * e2m1[nib & 7] * sc);
                }
            }
        }
        return cache;
    };
    const auto kc = pack(kf, ks), vc = pack(vf, vs);
    float *dq, *dg, *dout;
    void *dk, *dv;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    ck(cudaMalloc(&dk, kc.size()));
    ck(cudaMalloc(&dv, vc.size()));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, kc.data(), kc.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, vc.data(), vc.size(), cudaMemcpyHostToDevice));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap;
    a.kv_type = type, a.kv.cs = ks, a.kv.vcs = vs;
    auto attend = [&](int n, float* dst) {
        const size_t count = (size_t) n * H * HD;
        if (!decode) {
            mg::attn_prompt(a, n, nullptr);
            ck(cudaMemcpy(dst, dout, count * sizeof(float), cudaMemcpyDeviceToHost));
            return;
        }
        std::vector<int32_t> pos(n);
        for (int r = 0; r < n; ++r) pos[r] = (int32_t) (a.pos0 + r);
        int32_t* dp;
        float* scratch;
        ck(cudaMalloc(&dp, n * sizeof(int32_t)));
        ck(cudaMemcpy(dp, pos.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
        const size_t bytes = mg::attn_scratch_floats(n, H, HD) * sizeof(float);
        ck(cudaMalloc(&scratch, bytes));
        ck(cudaMemset(scratch, 0xFF, bytes));
        mg::Attn d;
        d.q = a.q, d.pos = dp, d.gate = a.gate, d.ld_gate = a.ld_gate, d.sh = a.sh;
        d.kv.c[0] = a.kv, d.kv_type = type, d.max_keys = keys;
        d.scratch = scratch, d.act = dout;
        mg::attn_decode(d, n, nullptr);
        std::vector<uint16_t> bits(count);
        ck(cudaMemcpy(bits.data(), dout, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (!window) {
            // A captured graph covers the full context even on its shortest call. Unused chunks stay untouched.
            std::vector<uint8_t> partial(bytes), replay(bytes);
            ck(cudaMemcpy(partial.data(), scratch, bytes, cudaMemcpyDeviceToHost));
            d.max_keys = std::max<int64_t>(keys, 524288);
            ck(cudaMemset(scratch, 0xFF, bytes));
            ck(cudaMemset(dout, 0xFF, count * sizeof(uint16_t)));
            mg::attn_decode(d, n, nullptr);
            ck(cudaMemcpy(replay.data(), scratch, bytes, cudaMemcpyDeviceToHost));
            std::vector<uint16_t> wide(count);
            ck(cudaMemcpy(wide.data(), dout, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            check(partial == replay && bits == wide, "global decode partials and output match at full grid size");
            if (type == mg::KvType::I8 && n <= mg::kRows) split_groups(d, a.pos0, n, bits);
        }
        std::transform(bits.begin(), bits.end(), dst, basalt::kernels::f32_from_bf16);
        ck(cudaFree(scratch));
        ck(cudaFree(dp));
    };
    std::vector<float> out(q.size()), again(q.size()), pipe(q.size());
    if (!decode) {
        mg::attn_prompt_ada_pipe_override(0);
        attend(rows, out.data());
        mg::attn_prompt_ada_pipe_override(1);
        attend(rows, pipe.data());
        check(std::memcmp(out.data(), pipe.data(), q.size() * sizeof(float)) == 0,
              std::string(name) + ": Ada pipelined double-buffer matches single-buffer bitwise");
    } else {
        mg::attn_prompt_ada_pipe_override(-1);
        attend(rows, out.data());
    }
    attend(rows, again.data());
    void *sk = nullptr, *sv = nullptr;
    if (!decode) {
        const size_t cell16 = (size_t) KV * HD * sizeof(__half);
        const size_t bytes = (size_t) cap * cell16;
        ck(cudaMalloc(&sk, bytes));
        ck(cudaMalloc(&sv, bytes));
        a.stage_k = sk;
        a.stage_v = sv;
        mg::attn_prompt_ada_pipe_override(-1);
        for (int pm = 0; pm <= 1; ++pm) {
            mg::attn_prompt_ada_pipe_override(pm);
            a.stage_state = nullptr;
            a.stage_state_bytes = 0;
            a.stage_bytes = bytes;
            attend(rows, again.data());
            check(std::memcmp(out.data(), again.data(), q.size() * sizeof(float)) == 0,
                  std::string(name) + ": staged fp16 planes match inline bits (pipe=" + std::to_string(pm) + ")");
            a.stage_bytes = (size_t) std::min(cap, keys) * cell16 - 1;
            attend(rows, again.data());
            check(std::memcmp(out.data(), again.data(), q.size() * sizeof(float)) == 0,
                  std::string(name) + ": undersized planes fall back to inline (pipe=" + std::to_string(pm) + ")");
            if (type == mg::KvType::I8 && window == 0 && std::min<int64_t>(cap, pos0 + rows) == pos0 + rows) {
                // Host-VMM slab path: stage 64 cells per slab and continue m/l state across key_begin/key_end.
                float* dstate = nullptr;
                const size_t state_bytes = (size_t) rows * H * 4 * 2 * sizeof(float);
                ck(cudaMalloc(&dstate, state_bytes));
                ck(cudaMemset(dstate, 0, state_bytes));
                a.stage_bytes = 64 * cell16;
                a.stage_state = dstate;
                a.stage_state_bytes = state_bytes;
                attend(rows, again.data());
                check(std::memcmp(out.data(), again.data(), q.size() * sizeof(float)) == 0,
                      std::string(name) + ": INT8 slabbed key_begin/key_end continuation matches inline bits (pipe=" +
                          std::to_string(pm) + ")");
                a.stage_state = nullptr;
                a.stage_state_bytes = 0;
                ck(cudaFree(dstate));
            }
        }
        mg::attn_prompt_ada_pipe_override(-1);
    }
    // Check every seventh row and the last. The prompt rounds its queries to fp16.
    // Decode keeps the residual as a second term, so compare against the full query.
    double max_err = 0, sum_sq = 0, ref_sq = 0;
    double max_relative = 0, worst_ref = 0, worst_out = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; r = r + 7 < rows || r == rows - 1 ? r + 7 : rows - 1) {
        const int64_t p = pos0 + r, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            const float* qr = &q[((size_t) r * H + h) * HD];
            s.assign((size_t) (p - lo + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = lo; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < HD; ++i)
                    d += (decode ? (double) qr[i] : fp16(qr[i])) * fp16(kf[(size_t) ((j * KV + kh) * HD + i)]);
                s[(size_t) (j - lo)] = d;
                mx = std::max(mx, d);
            }
            double l = 0;
            for (double& x : s) l += (x = std::exp(x - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * fp16(vf[(size_t) ((j * KV + kh) * HD + i)]);
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                if (decode && o != 0.0 && e / std::fabs(o) > max_relative) {
                    max_relative = e / std::fabs(o);
                    worst_ref = o;
                    worst_out = out[at];
                }
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("%s: max abs error %.3g, relative rms %.3g\n", name, max_err, rel);
    if (decode)
        std::printf("max relative error %.3g at reference %.6g, output %.6g\n", max_relative, worst_ref, worst_out);
    check(rel < 2e-3 && max_err < 2e-2, name);
    check(std::equal(out.begin(), out.end(), again.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits on a second call");
    // Recompute the last position alone with the same prefix and ring contents.
    const size_t at = (size_t) (rows - 1) * H * HD;
    a.q = dq + at, a.gate = dg + at, a.pos0 += rows - 1;
    attend(1, again.data());
    check(std::memcmp(again.data(), out.data() + at, H * HD * 4) == 0, "the same bits alone and at the end of a batch");
    if (sk) ck(cudaFree(sk));
    if (sv) ck(cudaFree(sv));
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    if (argc > 1 && std::strcmp(argv[1], "--quick") == 0) {
        // Small coverage set for compute-sanitizer racecheck runs (all four formats and slab path).
        run("quick f16 sliding", 2048, 4128, 3000, 64, 0.25);
        run("quick int8 global slab", 0, 4352, 4096, 64, 0.25, mg::KvType::I8);
        run("quick fp8 global", 0, 4352, 4096, 64, 0.25, mg::KvType::F8);
        run("quick nvfp4 global", 0, 4352, 4096, 64, 0.25, mg::KvType::N4);
        std::printf("%s\n", g_failures ? "FAILED" : "all ok");
        return g_failures ? 1 : 0;
    }
    run("sliding window 2048, ring of 4128, rows 3000..3299", 2048, 4128, 3000, 300, 0.25);
    run("global, rows 2048..2347 over every key", 0, 2048 + 300, 2048, 300, 0.25);
    run("global, sharp scores, rows 0..199", 0, 200, 0, 200, 0.6);
    run("int8, global, expanded planes", 0, 4352, 4096, 160, 0.25, mg::KvType::I8);
    run("int8, global, both sides of a tile boundary", 0, 128, 29, 68, 0.25, mg::KvType::I8);
    run("int8, sliding window, ring wrap", 2048, 4128, 4093, 99, 0.25, mg::KvType::I8);
    run("int8 decode, unequal cell strides", 0, 128, 29, 16, 0.25, mg::KvType::I8, true);
    run("int8 decode, five rows from zero", 0, 128, 0, 5, 0.25, mg::KvType::I8, true);
    run("int8 decode, four rows straddling a tile", 0, 160, 127, 4, 0.25, mg::KvType::I8, true);
    run("int8 decode, one and two tiles in the same group", 0, 1088, 1017, 63, 0.25, mg::KvType::I8, true);
    run("int8 decode, across 4096 keys", 0, 4160, 4089, 16, 0.25, mg::KvType::I8, true);
    run("int8 decode, unequal strides across ring wrap", 2048, 4128, 4120, 16, 0.25, mg::KvType::I8, true);
    run("fp8, global, pos0 4096 rows 160", 0, 4352, 4096, 160, 0.25, mg::KvType::F8);
    run("fp8, global, both sides of a tile boundary", 0, 128, 29, 68, 0.25, mg::KvType::F8);
    run("fp8, sliding window, ring wrap", 2048, 4128, 4093, 99, 0.25, mg::KvType::F8);
    run("nvfp4, global, pos0 4096 rows 160", 0, 4352, 4096, 160, 0.25, mg::KvType::N4);
    run("nvfp4, global, both sides of a tile boundary", 0, 128, 29, 68, 0.25, mg::KvType::N4);
    run("nvfp4, sliding window, ring wrap", 2048, 4128, 4093, 99, 0.25, mg::KvType::N4);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
