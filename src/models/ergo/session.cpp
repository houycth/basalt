// src/models/ergo/session.cpp - one conversation over a loaded Ergo. A prompt chunk and a decode window take the same
// path, a layer at a time over their rows: the attention over the keys and values every layer keeps by position, then the
// dense block or the routed experts, which the ExpertStore brings to the card a batch at a time while the next batch's
// file reads run.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/models/ergo/kernels.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/ram_load.hpp"
#include "models/ergo/card_tier.hpp"
#include "models/ergo/expert_batch.hpp"
#include "models/ergo/expert_profile.hpp"
#include "models/ergo/expert_store.hpp"
#include "models/ergo/expert_usage.hpp"
#include "models/ergo/model.hpp"
#include "models/ergo/pair_plan.hpp"
#include "models/ergo/peer_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::ergo {
namespace {

namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

constexpr int kWindowRows = 8;                 // the rows of one decode window, and of one matrix-vector product
constexpr int kMinChunkRows = 64;              // a prompt chunk's rows: the largest power of two the card has room for
constexpr int kMaxChunkRows = 2048;
constexpr uint64_t kScoresBytes = 256ull << 20;   // the attention's softmax workspace: it sets the rows of one attention step
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kHeadroomBytes = 768 * kMiB;   // as the model's plan leaves (model.cpp)
constexpr int kPickSlots = 32;
// A plan's ranks: the second card's experts first, then the main card's by where the store has them. Batches are cut
// where the second card's end and where the file's begin.
constexpr int kRankPeer = 0;
constexpr int kRankStore = 1;
constexpr int kRankFile = kRankStore + (int) ExpertStore::Home::File;
constexpr int kPlanSplits = 2;

AttnArgs attn_args(const Geometry& g, int layer) {
    AttnArgs a;
    a.heads = g.heads;
    a.kv_heads = g.kv_heads;
    a.head_dim = g.head_dim;
    a.eps = g.rms_eps;
    a.rope = !g.full_layer(layer);
    a.rope_base = g.rope_base;
    a.window = g.full_layer(layer) ? 0 : g.window;
    a.scale = 1.0f / std::sqrt((float) g.head_dim);
    return a;
}

uint64_t cache_bytes(const Geometry& g, int64_t context) {
    return (uint64_t) context * (uint64_t) (g.kv_heads * g.head_dim) * sizeof(uint16_t);
}

uint64_t kv_bytes(const Geometry& g, int64_t context) { return 2 * cache_bytes(g, context) * (uint64_t) g.n_layers; }

// The widest input of a dense product: the hidden rows, the dense block's and the shared expert's inner rows.
int widest_input(const Geometry& g) { return std::max({g.n_embd, g.n_dense > 0 ? g.n_ff_dense : 0, g.n_moe_layers() > 0 ? g.n_ff_shared : 0}); }

uint64_t scores_floats(const Geometry& g, int64_t context, int rows) {
    const uint64_t one_row = (uint64_t) g.heads * (uint64_t) context;
    return std::max<uint64_t>(one_row, std::min<uint64_t>(kScoresBytes / sizeof(float), one_row * (uint64_t) rows));
}

// Every device buffer a forward of `rows` rows uses, in bytes, in the order `Session::init` takes them.
std::vector<uint64_t> forward_buffers(const Geometry& g, int64_t context, int rows) {
    const uint64_t R = (uint64_t) rows, E = (uint64_t) g.n_embd, K = (uint64_t) g.n_used, pairs = R * K, f = sizeof(float);
    const bool moe = g.n_moe_layers() > 0;
    std::vector<uint64_t> b;
    for (int i = 0; i < 7; ++i) b.push_back(R * E * f);                                   // x, x2, xn, branch, normed, q, attn
    b.push_back(R * (uint64_t) ((g.heads + 2 * g.kv_heads) * g.head_dim) * f);            // qkv
    b.push_back(R * (uint64_t) widest_input(g) * f);                                      // wide
    b.push_back(mmq::q8_bytes((int64_t) R, widest_input(g)));                             // xq_dense
    b.push_back(bk::native_q8_1_bytes(widest_input(g), kWindowRows));                     // q8
    b.push_back((R + 1) * 2 * sizeof(int32_t));                                           // row_bounds
    b.push_back(std::max<uint64_t>(pairs, R) * sizeof(int32_t));                          // ident
    b.push_back(scores_floats(g, context, rows) * f);                                     // scores
    b.push_back((uint64_t) kWindowRows * E * f);                                          // fin
    b.push_back((uint64_t) kWindowRows * (uint64_t) g.n_vocab * f);                       // logits
    b.push_back(kPickSlots * sizeof(int32_t));                                            // pick
    b.push_back((bk::row_logprobs_scratch_floats(kWindowRows, g.n_vocab) + (uint64_t) kWindowRows * bk::kLogprobStride) * f);   // lp
    if (!moe) return b;
    b.push_back(R * (uint64_t) g.n_expert * f);                                           // router logits
    b.push_back(pairs * sizeof(int32_t));                                                 // ids
    b.push_back(pairs * f);                                                               // weights
    for (int i = 0; i < 3; ++i) b.push_back(pairs * sizeof(int32_t));                     // pair_row, pair_expert, pair_of
    b.push_back((uint64_t) PairPlan::bounds_capacity(g.n_expert, ExpertStore::kBatch, kPlanSplits) * sizeof(int32_t));   // bounds
    b.push_back(pairs * (uint64_t) g.n_ff_exp * f);                                       // u
    b.push_back(pairs * E * f);                                                           // d
    b.push_back(mmq::q8_bytes((int64_t) pairs, std::max(g.n_embd, g.n_ff_exp)));          // xq_pairs
    return b;
}

uint64_t forward_bytes(const Geometry& g, int64_t context, int rows) {
    const std::vector<uint64_t> b = forward_buffers(g, context, rows);
    return std::accumulate(b.begin(), b.end(), uint64_t{0});
}

class Session final : public model::ModelSession {
public:
    explicit Session(ErgoModel& m) : m_(m), g_(m.geo()) {}
    ~Session() override {
        if (stream_) cudaStreamSynchronize(stream_);
        log_served();
        if (store_) profile_.save(usage_, peer_.get(), card_tier_, "the session ended");
        peer_.reset();
        store_.reset();
        for (void* p : bufs_) cudaFree(p);
        for (void* p : pinned_) cudaFreeHost(p);
        if (d_hist_) cudaFree(d_hist_);
        if (ids_ready_) cudaEventDestroy(ids_ready_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    bool init(std::string& err) {
        if (!mmq::built()) {
            err = "this build has no MMQ kernels, which the routed experts run on";
            return false;
        }
        if (g_.n_moe_layers() > 0 && !(mmq::fits(kTypeNvfp4, g_.n_ff_exp) && mmq::fits(kTypeNvfp4, g_.n_embd))) {
            err = "the MMQ kernels have no tile for this card's NVFP4 expert products";
            return false;
        }
        if (cudaStreamCreate(&stream_) != cudaSuccess || cudaEventCreateWithFlags(&ids_ready_, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the session's stream";
            return false;
        }
        return open_caches(err) && open_forward(err) && open_store(err) && open_usage(err) && open_peer(err);
    }

    // The profile's experts come in once the weights are loaded, before the first request.
    bool warm(std::string& err) { return !store_ || profile_.warm(*store_, peer_.get(), card_tier_, stream_, err); }

    model::Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens < 1) return {model::Status::Error, "ergo: an empty window"};
        std::string err;
        window_ = true;
        for (int t0 = 0; t0 < r.n_tokens; t0 += kWindowRows) {
            const int n = std::min(kWindowRows, r.n_tokens - t0);
            const bool last = t0 + n == r.n_tokens;
            const bool want = r.row_tokens || (last && (r.next_token || r.logits));
            const int head = !want ? 0 : r.row_tokens ? n : 1;
            if (!run_rows(r.tokens + t0, n, r.pos + t0, head, err)) return {model::Status::Error, "ergo: " + err};
            if (!want) continue;
            if (!pick(r, t0, head, err)) return {model::Status::Error, "ergo: " + err};
            if (r.row_tokens) std::copy(picks_.begin(), picks_.begin() + n, r.row_tokens + t0);
            if (last && r.next_token) *r.next_token = picks_[(size_t) head - 1];
            if (last && r.logits)
                cudaMemcpyAsync(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "ergo: the window failed"};
        return {};
    }

    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        std::string err;
        window_ = false;
        if (profile_.due()) profile_.save(usage_, peer_.get(), card_tier_, "between requests");
        const int chunk = m_.flags().diag_rows > 0 ? std::min(rows_, m_.flags().diag_rows) : rows_;
        for (int t0 = 0; t0 < r.n_tokens; t0 += chunk) {
            if (r.stop && r.stop()) break;
            const int n = std::min(chunk, r.n_tokens - t0);
            // a chunk takes minutes when its experts come from the file: every layer says how far the chunk is
            after_layer_ = [this, &r, t0, n](int l) {
                core::progress_at("reading the prompt: past layer", l, r.pos + t0);
                if (r.live) r.live(t0 + (int) ((int64_t) n * (l + 1) / g_.n_layers));
            };
            const bool ran = run_rows(r.tokens + t0, n, r.pos + t0, 0, err);
            after_layer_ = nullptr;
            if (!ran) return {model::Status::Error, "ergo: " + err};
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "ergo: the prompt failed"};
            if (r.progress) r.progress(t0 + n);
        }
        return {};
    }

    model::Result set_logit_bias(const float* bias) override {
        bias_on_ = bias != nullptr;
        std::string err;
        if (bias_on_ && !device_bias(d_bias_, bias, err)) return {model::Status::Error, "ergo: " + err};
        return {};
    }

    // a draw of one row again, with the tokens the mask bans
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override {
        std::string err;
        if (row < 0 || row >= last_rows_) return {model::Status::Error, "ergo: the row is not in the last window"};
        if (bias != nullptr && !device_bias(d_mask_, bias, err)) return {model::Status::Error, "ergo: " + err};
        if (allow_mask != nullptr && !device_allow(d_allow_, allow_mask, err))
            return {model::Status::Error, "ergo: " + err};
        bk::SamplerParams sp = sampling_;
        sp.logit_bias = bias != nullptr ? d_mask_ : (bias_on_ ? d_bias_ : nullptr);
        sp.allow_mask = allow_mask != nullptr ? d_allow_ : nullptr;
        sp.n_drawn = 0;   // the row is drawn again under the mask, whatever its draft was
        sp.counter += (uint64_t) row;
        int32_t* again = pick_ + kPickSlots - 1;
        bk::sample_tokens(logits_ + (size_t) row * g_.n_vocab, 1, g_.n_vocab, history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr,
                          history_len_, sp, again, stream_);
        int32_t t = 0;
        if (cudaMemcpyAsync(&t, again, sizeof t, cudaMemcpyDeviceToHost, stream_) != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "ergo: the masked draw failed"};
        token = t;
        return {};
    }

    model::Result copy_logits(int row, float* out) override {
        if (row < 0 || row >= last_rows_) return {model::Status::Error, "ergo: the session keeps the last window's logits only"};
        cudaMemcpy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost);
        return {};
    }

    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (row0 < 0 || n < 1 || row0 + n > last_rows_) return {model::Status::Error, "ergo: the session keeps the last window's logits only"};
        float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
        int32_t* d_pick = pick_ + kWindowRows;
        cudaMemcpyAsync(d_pick, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        bk::row_logprobs(logits_ + (size_t) row0 * g_.n_vocab, n, g_.n_vocab, d_pick, top, d_out, lp_, stream_);
        cudaMemcpyAsync(out, d_out, (size_t) n * bk::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        return cudaStreamSynchronize(stream_) == cudaSuccess ? model::Result{} : model::Result{model::Status::Error, "ergo: logprobs failed"};
    }

    ExpertCounts expert_counts() const override {
        if (!store_) return {};
        // the card computes every expert: one it held is a hit, one copied to it from RAM or the file came over the bus
        const ExpertStore::Counts& c = store_->counts();
        return {c.card, c.card, c.ram + c.file, c.file};
    }

    std::vector<CardExperts> experts_by_card() const override {
        if (!store_) return {};
        int device = 0;
        cudaGetDevice(&device);
        return {{device, store_->device_slots(), store_->device_bytes()}};
    }

    // Every layer keeps its keys and values by position, so nothing runs ahead of a checkpoint: it holds no bytes, and a
    // read from an earlier position writes over the rows after it.
    model::Result running_state(int64_t pos, bool save, core::RunningState& state) override {
        if (save && pos > length_) return {model::Status::Error, "ergo: a checkpoint past the session's position"};
        state.stream = stream_;
        return {};
    }

    int64_t kv_bytes() const override { return (int64_t) ergo::kv_bytes(g_, m_.context()); }

    std::string info_words() const override {
        return "chunk_rows=" + std::to_string(rows_) + (store_ ? " ram_experts=" + std::to_string(store_->ram_places()) : std::string());
    }

private:
    // ---- memory --------------------------------------------------------------------------------------------------------

    // The second card of gpu-mode peer, or 0 without one.
    int peer_device() const {
        const model::GpuCards& gpus = m_.flags().gpus;
        return gpus.mode == program::GpuMode::Peer && gpus.cards.size() > 1 ? gpus.cards[1].device : 0;
    }

    // The use counts the ranked tiers share, seeded by the profile the start places from, and the experts the main card
    // keeps from token to token (card_tier.hpp).
    bool open_usage(std::string& err) {
        if (!store_) return true;
        const model::LoadRequest& flags = m_.flags();
        usage_.open(g_.n_moe_layers() * g_.n_expert);
        profile_.open(g_.n_layers, g_.n_dense, g_.n_expert, flags.expert_profile_save, flags.expert_profile_save_min);
        if (!flags.expert_profile.empty() && !profile_.read(flags.expert_profile, usage_, err)) return false;
        card_tier_.open(usage_, *store_, g_.n_expert);
        bool ok = true;
        held_ = (int32_t*) take((uint64_t) g_.n_expert * sizeof(int32_t), ok);
        h_held_ = take_pinned<int32_t>((uint64_t) g_.n_expert, ok);
        if (!ok) {
            err = "out of memory for the held experts' table";
            return false;
        }
        if (card_tier_.slots() > 0)
            basalt::log::info("basalt ergo", "the card keeps its %d most used experts from token to token", card_tier_.slots());
        return true;
    }

    // The second card takes the most used experts and computes them (peer_tier.hpp).
    bool open_peer(std::string& err) {
        if (peer_device() == 0 || g_.n_moe_layers() == 0) return true;
        PeerCardSpec spec;
        spec.device = peer_device();
        spec.n_embd = g_.n_embd;
        spec.n_ff = g_.n_ff_exp;
        spec.n_expert = g_.n_expert;
        spec.blob_bytes = blob_bytes();
        spec.max_rows = rows_;
        spec.max_pairs = rows_ * g_.n_used;
        spec.bounds_entries = PairPlan::bounds_capacity(g_.n_expert, ExpertStore::kBatch, kPlanSplits);
        spec.reserve_bytes = (uint64_t) m_.flags().peer_reserve_mib * kMiB;
        spec.layers = g_.n_moe_layers();
        peer_ = std::make_unique<PeerTier>();
        if (!peer_->open(std::move(spec), usage_, *store_, err)) return false;
        basalt::log::info("basalt ergo", "second card (CUDA device %d): room for the %d most used experts (%.1f GiB), which it computes",
                          peer_device(), peer_->slots(), (double) peer_->slot_bytes() / (double) (1ull << 30));
        return true;
    }

    // The second card gets every MoE layer's {up, down} scales per expert, read back from the main card. The session
    // opens before the weights are loaded, so this waits for the first rows.
    bool send_peer_scales(std::string& err) {
        if (!peer_ || peer_scaled_) return true;
        const size_t per_layer = (size_t) g_.n_expert * 2;
        std::vector<float> scales((size_t) g_.n_moe_layers() * per_layer, 0.f);
        for (int l = g_.n_dense; l < g_.n_layers; ++l) {
            const DevTensor* t = T(l, "ffn_exp_scale.weight", err);
            if (!t) return false;
            if (t->bytes != per_layer * sizeof(float) ||
                cudaMemcpy(scales.data() + (size_t) (l - g_.n_dense) * per_layer, t->ptr, t->bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "blk." + std::to_string(l) + ".ffn_exp_scale.weight cannot be read for the second card";
                return false;
            }
        }
        peer_scaled_ = peer_->set_scales(scales);
        if (!peer_scaled_) err = "the second card did not take the experts' scales";
        return peer_scaled_;
    }

    void* take(uint64_t bytes, bool& ok) {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<uint64_t>(bytes, 16)) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            return nullptr;
        }
        bufs_.push_back(p);
        return p;
    }

    template <typename T>
    T* take_pinned(uint64_t count, bool& ok) {
        void* p = nullptr;
        const unsigned flags = peer_device() > 0 ? cudaHostAllocPortable : cudaHostAllocDefault;   // a second card reads the plan's tables
        if (!ok || cudaHostAlloc(&p, std::max<uint64_t>(count * sizeof(T), 16), flags) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            return nullptr;
        }
        pinned_.push_back(p);
        return (T*) p;
    }

    // every layer's keys and values, a cell per position
    bool open_caches(std::string& err) {
        bool ok = true;
        const uint64_t bytes = cache_bytes(g_, m_.context());
        for (int l = 0; l < g_.n_layers; ++l) {
            k_cache_.push_back(take(bytes, ok));
            v_cache_.push_back(take(bytes, ok));
        }
        if (!ok) err = "out of device memory for the attention caches of " + std::to_string(m_.context()) + " positions";
        return ok;
    }

    // The largest chunk the card has room for beside its expert slots. A token passes n_used experts of every MoE layer,
    // so slots hold their experts from token to token only past that many: with room for more the chunk takes a quarter
    // of it, with less it takes what it needs, since a chunk passes nearly every expert whatever its rows.
    int choose_rows() const {
        size_t free_bytes = 0, total_bytes = 0;
        cudaMemGetInfo(&free_bytes, &total_bytes);
        const uint64_t kept = (uint64_t) blob_bytes() * 2 * ExpertStore::kBatch + kHeadroomBytes + (uint64_t) m_.flags().vram_reserve_mib * kMiB;
        const uint64_t spare = free_bytes > kept ? free_bytes - kept : 0;
        const uint64_t token_experts = (uint64_t) blob_bytes() * (uint64_t) g_.n_used * (uint64_t) g_.n_moe_layers();
        const uint64_t room = spare > token_experts ? spare / 4 : spare;
        int rows = kMaxChunkRows;
        while (rows > kMinChunkRows && forward_bytes(g_, m_.context(), rows) > room) rows /= 2;
        return rows;
    }

    bool open_forward(std::string& err) {
        rows_ = choose_rows();
        const std::vector<uint64_t> sizes = forward_buffers(g_, m_.context(), rows_);
        bool ok = true;
        size_t at = 0;
        auto next = [&]() { return take(sizes[at++], ok); };
        for (float** p : {&x_, &x2_, &xn_, &branch_, &normed_, &q_, &attn_, &qkv_, &wide_}) *p = (float*) next();
        xq_dense_ = next();
        q8_ = next();
        row_bounds_ = (int32_t*) next();
        ident_ = (int32_t*) next();
        scores_ = (float*) next();
        scores_floats_ = scores_floats(g_, m_.context(), rows_);
        fin_ = (float*) next();
        logits_ = (float*) next();
        pick_ = (int32_t*) next();
        lp_ = (float*) next();
        const int pairs = rows_ * g_.n_used;
        if (g_.n_moe_layers() > 0) {
            router_logits_ = (float*) next();
            ids_ = (int32_t*) next();
            weights_ = (float*) next();
            for (int32_t** p : {&pair_row_, &pair_expert_, &pair_of_, &bounds_}) *p = (int32_t*) next();
            u_ = (float*) next();
            d_ = (float*) next();
            xq_pairs_ = next();
            h_ids_ = take_pinned<int32_t>((uint64_t) pairs, ok);
            h_pair_row_ = take_pinned<int32_t>((uint64_t) pairs, ok);
            h_pair_expert_ = take_pinned<int32_t>((uint64_t) pairs, ok);
            h_pair_of_ = take_pinned<int32_t>((uint64_t) pairs, ok);
            h_bounds_ = take_pinned<int32_t>((uint64_t) PairPlan::bounds_capacity(g_.n_expert, ExpertStore::kBatch, kPlanSplits), ok);
        }
        h_embed_ = take_pinned<float>((uint64_t) rows_ * g_.n_embd, ok);
        int32_t* h_row_bounds = take_pinned<int32_t>((uint64_t) (rows_ + 1) * 2, ok);
        if (!ok) {
            err = "out of device memory for the forward buffers of " + std::to_string(rows_) + " rows";
            return false;
        }
        for (int n = 0; n <= rows_; ++n) {   // entry n is the bounds {0, n} of a product over n rows
            h_row_bounds[2 * n] = 0;
            h_row_bounds[2 * n + 1] = n;
        }
        cudaMemcpyAsync(row_bounds_, h_row_bounds, (size_t) (rows_ + 1) * 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        mmq::iota(ident_, std::max(pairs, rows_), stream_);
        return cudaStreamSynchronize(stream_) == cudaSuccess || (err = "the forward tables failed", false);
    }

    uint64_t blob_bytes() const {
        uint64_t blob = 0;
        for (const ExpertLayer& layer : m_.pack().experts) blob = std::max(blob, layer.blob_bytes);
        return blob;
    }

    // The card's slots take what is left of it; RAM grows to what the system has free above its reserve.
    bool open_store(std::string& err) {
        if (g_.n_moe_layers() == 0) return true;
        const uint64_t blob = blob_bytes(), all = (uint64_t) g_.n_moe_layers() * (uint64_t) g_.n_expert;
        size_t free_bytes = 0, total_bytes = 0;
        cudaMemGetInfo(&free_bytes, &total_bytes);
        const uint64_t kept = kHeadroomBytes + (uint64_t) m_.flags().vram_reserve_mib * kMiB;
        ExpertStoreSpec spec;
        spec.path = m_.path();
        spec.fd = m_.fd();
        spec.n_expert = g_.n_expert;
        spec.blob_bytes = blob;
        for (int l = g_.n_dense; l < g_.n_layers; ++l)
            spec.layer_offsets.push_back(m_.pack().experts_range.offset + m_.pack().experts[(size_t) l].offset);
        spec.portable = peer_device() > 0;
        spec.device_slots = (int) std::min<uint64_t>(all, free_bytes > kept ? (free_bytes - kept) / blob : 0);
        if (m_.flags().expert_cache > 0) spec.device_slots = std::min(spec.device_slots, m_.flags().expert_cache);   // --expert-cache
        const uint64_t ram_room = m_.flags().resident_budget > 0
                                      ? m_.flags().resident_budget
                                      : core::ram_tier_room(platform::available_memory(), core::plan_reserve(platform::ram_reserve()), true);
        spec.ram_places = (int) std::min<uint64_t>(all, ram_room / blob);
        store_ = std::make_unique<ExpertStore>();
        if (!store_->open(spec, err)) return false;
        basalt::log::info("basalt ergo", "experts: %d of %llu on the card (%.1f GiB), up to %d in RAM (%.1f GiB), the rest read from the file; prompt chunks of %d rows",
                          spec.device_slots, (unsigned long long) all, (double) spec.device_slots * (double) blob / (double) (1ull << 30), spec.ram_places,
                          (double) spec.ram_places * (double) blob / (double) (1ull << 30), rows_);
        return true;
    }

    // ---- the forward ---------------------------------------------------------------------------------------------------

    const DevTensor* T(int l, const char* suffix, std::string& err) const {
        const DevTensor* t = m_.tensor(l, suffix);
        if (!t) err = "the pack has no blk." + std::to_string(l) + "." + suffix;
        return t;
    }
    const float* F(int l, const char* suffix) const {
        const DevTensor* t = m_.tensor(l, suffix);
        return t ? (const float*) t->ptr : nullptr;
    }

    // y[r] = W x[r] for R rows: a chunk through the tensor-core MMQ product, a window through the matrix-vector kernel
    void gemm(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int R) {
        if (R > kWindowRows && mmq::fits(w->type, n_out)) {
            load_mmq(w->type, n_out);
            mmq::quantize(x, nullptr, xq_dense_, w->type, n_in, n_in, R, stream_);
            mmq::Product p;
            p.w = w->ptr;
            p.type = w->type;
            p.w_rows = n_out;
            p.w_cols = n_in;
            p.expert_bytes = mmq::matrix_bytes(w->type, n_out, n_in);
            p.n = 1;
            p.xq = xq_dense_;
            p.bounds = row_bounds_ + 2 * R;
            p.ids = ident_;
            p.total_rows = R;
            p.max_rows = R;
            p.dst = y;
            p.ld_dst = n_out;
            mmq_.run(p, stream_);
            return;
        }
        for (int r0 = 0; r0 < R; r0 += kWindowRows) {
            const int n = std::min(kWindowRows, R - r0);
            bk::native_quantize_q8_1(x + (size_t) r0 * n_in, q8_, n_in, n, stream_);
            bk::native_mmvq(w->type, w->ptr, q8_, y + (size_t) r0 * n_out, n_in, n_out, n, stream_);
        }
    }

    void load_mmq(int type, int64_t w_rows) {
        if (loaded_.insert({type, w_rows}).second) mmq::load(type, w_rows);
    }

    bool run_rows(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err) {
        if (pos0 + R > m_.context()) {
            err = "position " + std::to_string(pos0 + R - 1) + " is past the context of " + std::to_string(m_.context());
            return false;
        }
        if (pos0 > length_) {
            err = "position " + std::to_string(pos0) + " does not follow the state's " + std::to_string(length_);
            return false;
        }
        if (!m_.embedding_rows(tokens, R, h_embed_)) {
            err = "a token is out of the vocabulary, or its embedding row cannot be read";
            return false;
        }
        length_ = pos0 + R;   // a position before the end drops the rows after it: every layer's cells are by position
        if (!send_peer_scales(err)) return false;
        usage_.fold();
        if (peer_) peer_->begin_pass(R > kWindowRows);
        const int E = g_.n_embd;
        cudaMemcpyAsync(x_, h_embed_, (size_t) R * E * sizeof(float), cudaMemcpyHostToDevice, stream_);
        for (int l = 0; l < g_.n_layers; ++l) {
            if (!layer(l, pos0, R, err)) return false;
            core::progress_tick();
            if (after_layer_) after_layer_(l);
            if (dumping()) dump("hidden", l, pos0, x_, (size_t) R * E * sizeof(float));
        }
        if (head_rows > 0 && !head(R, head_rows, err)) return false;
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
            err = std::string("CUDA: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    bool layer(int l, int64_t pos0, int R, std::string& err) {
        const int E = g_.n_embd;
        bk::rms_norm_rows(x_, F(l, "attn_norm.weight"), xn_, R, E, g_.rms_eps, stream_);
        if (!attention(l, pos0, R, err)) return false;
        close_branch(l, "attn_post_norm.weight", "attn_resid_scale.weight", R);
        bk::rms_norm_rows(x_, F(l, "ffn_norm.weight"), xn_, R, E, g_.rms_eps, stream_);
        if (!(g_.moe_layer(l) ? moe(l, pos0, R, err) : dense_block(l, R, err))) return false;
        close_branch(l, "ffn_post_norm.weight", "ffn_resid_scale.weight", R);
        return true;
    }

    // x = post_norm(branch) + resid_scale * x: the branch's gate is in its norm weight
    void close_branch(int l, const char* post_norm, const char* resid_scale, int R) {
        const int E = g_.n_embd;
        bk::rms_norm_rows(branch_, F(l, post_norm), normed_, R, E, g_.rms_eps, stream_);
        gate_add(normed_, x_, F(l, resid_scale), R, E, x2_, stream_);
        std::swap(x_, x2_);
    }

    // xn -> branch
    bool attention(int l, int64_t pos0, int R, std::string& err) {
        const DevTensor* qkv = T(l, "attn_qkv.weight", err);
        const DevTensor* out = T(l, "attn_output.weight", err);
        if (!qkv || !out) return false;
        const AttnArgs a = attn_args(g_, l);
        const int E = g_.n_embd;
        gemm(qkv, xn_, qkv_, E, qkv_width(a), R);
        attn_prepare(qkv_, F(l, "attn_q_norm.weight"), F(l, "attn_k_norm.weight"), a, pos0, R, q_, k_cache_[(size_t) l], v_cache_[(size_t) l], stream_);
        // as many rows a step as the softmax workspace holds at the widest span of the chunk
        const int64_t span = a.window > 0 ? std::min<int64_t>(a.window, pos0 + R) : pos0 + R;
        const int step = (int) std::clamp<uint64_t>(scores_floats_ / ((uint64_t) a.heads * (uint64_t) span), 1, (uint64_t) R);
        for (int r0 = 0; r0 < R; r0 += step) {
            const int n = std::min(step, R - r0);
            attn_mix(q_ + (size_t) r0 * E, k_cache_[(size_t) l], v_cache_[(size_t) l], a, pos0 + r0, n, scores_, attn_ + (size_t) r0 * E, stream_);
        }
        gemm(out, attn_, branch_, E, E, R);
        return true;
    }

    // xn -> branch: down(relu(up xn)^2)
    bool dense_block(int l, int R, std::string& err) {
        const DevTensor* up = T(l, "ffn_up.weight", err);
        const DevTensor* down = T(l, "ffn_down.weight", err);
        if (!up || !down) return false;
        feed_forward(up, down, g_.n_ff_dense, R, branch_);
        return true;
    }

    void feed_forward(const DevTensor* up, const DevTensor* down, int inner, int R, float* out) {
        gemm(up, xn_, wide_, g_.n_embd, inner, R);
        relu_squared(wide_, (int64_t) R * inner, wide_, stream_);
        gemm(down, wide_, out, inner, g_.n_embd, R);
    }

    // xn -> branch: the routed experts' normed, weighted sum plus the shared expert
    bool moe(int l, int64_t pos0, int R, std::string& err) {
        const DevTensor* up = T(l, "ffn_up_shexp.weight", err);
        const DevTensor* down = T(l, "ffn_down_shexp.weight", err);
        if (!up || !down) return false;
        const int E = g_.n_embd, K = g_.n_used;
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = E;
        ra.k = K;
        ra.weight_scale = g_.expert_scale;
        ra.gate = bk::RouterGate::Sigmoid;
        if (window_ && m_.flags().route.prior > 0.0f) {   // --route-prior: a decode window leans to the experts in memory
            ra.prior = m_.flags().route.prior;
            ra.held.add(held_experts(l - g_.n_dense));
        }
        bk::router(xn_, F(l, "ffn_gate_inp.weight"), F(l, "ffn_exp_probs_b.bias"), R, ra, router_logits_, ids_, weights_, stream_);
        cudaMemcpyAsync(h_ids_, ids_, (size_t) R * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (peer_) cudaMemcpyAsync(peer_->input_rows(), xn_, (size_t) R * E * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaEventRecord(ids_ready_, stream_);
        // the shared expert runs on the card while the host places the routed ones
        feed_forward(up, down, g_.n_ff_shared, R, x2_);
        bk::rms_norm_rows(x2_, F(l, "ffn_post_shexp_norm.weight"), branch_, R, E, g_.rms_eps, stream_);
        const auto waited = std::chrono::steady_clock::now();
        const bool routed = cudaEventSynchronize(ids_ready_) == cudaSuccess;
        card_wait_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - waited).count();
        if (!routed) {
            err = "the router failed";
            return false;
        }
        if (dumping()) dump("route", l, pos0, nullptr, 0, h_ids_, (size_t) R * K * sizeof(int32_t));
        const int tl = l - g_.n_dense;
        plan_pairs(tl, R);
        for (int32_t expert : plan_.order()) usage_.use(tl * g_.n_expert + expert, plan_.pairs_of(expert));
        if (peer_ && !peer_->launch(tl, plan_, host_tables(), R, err)) return false;
        if (!run_batches(l, tl, err) || !take_peer_rows(err)) return false;
        routed_combine(d_, pair_of_, ids_, weights_, F(l, "ffn_post_exp_norm.weight"), R, K, E, g_.rms_eps, normed_, stream_);
        add_rows(normed_, branch_, (int64_t) R * E, branch_, stream_);
        return true;
    }

    // The layer's table for --route-prior on its way to the card: 0 for an expert a card or RAM has, -1 for one only
    // the file has. The host waits for the layer's routing before it writes the table again.
    const int32_t* held_experts(int tl) {
        for (int expert = 0; expert < g_.n_expert; ++expert) {
            const bool held = (peer_ && peer_->has(tl, expert)) || store_->home(tl, expert) != ExpertStore::Home::File;
            h_held_[expert] = held ? 0 : core::kNotResident;
        }
        cudaMemcpyAsync(held_, h_held_, (size_t) g_.n_expert * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        return held_;
    }

    // The layer's pairs, the experts ordered by how near they are (the second card's first, then the main card's, the
    // file's last in batches of their own, so their reads overlap the work on the others), and the tables on their way
    // to the card.
    void plan_pairs(int tl, int R) {
        const size_t bytes = (size_t) R * g_.n_used * sizeof(int32_t);
        plan_.build(h_ids_, R, g_.n_used, g_.n_expert, ExpertStore::kBatch, {kRankStore, kRankFile},
                    [&](int expert) { return peer_ && peer_->has(tl, expert) ? kRankPeer : kRankStore + (int) store_->home(tl, expert); },
                    host_tables());
        cudaMemcpyAsync(pair_row_, h_pair_row_, bytes, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(pair_expert_, h_pair_expert_, bytes, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(pair_of_, h_pair_of_, bytes, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(bounds_, h_bounds_, (size_t) plan_.bounds_entries() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }

    PairPlan::Tables host_tables() const { return {h_pair_row_, h_pair_expert_, h_pair_of_, h_bounds_}; }

    // The main card's batches: each is brought to the card while the next one's file reads run.
    bool run_batches(int l, int tl, std::string& err) {
        const uint8_t* blobs[ExpertStore::kBatch];
        const std::vector<ExpertBatch>& batches = plan_.batches();
        const int32_t* order = plan_.order().data();
        size_t b = 0;
        while (b < batches.size() && batches[b].rank == kRankPeer) ++b;
        if (b < batches.size() && !store_->read_ahead(tl, order + batches[b].first, batches[b].count, err)) return false;
        for (; b < batches.size(); ++b) {
            if (!store_->acquire(tl, order + batches[b].first, batches[b].count, stream_, blobs, err)) return false;
            if (peer_) peer_->admit(tl, order + batches[b].first, batches[b].count);
            card_tier_.admit(tl, order + batches[b].first, batches[b].count, peer_.get());
            if (b + 1 < batches.size() && !store_->read_ahead(tl, order + batches[b + 1].first, batches[b + 1].count, err)) return false;
            run_batch(l, batches[b], blobs);
        }
        return true;
    }

    // One batch's pairs on the main card (expert_batch.hpp).
    void run_batch(int l, const ExpertBatch& batch, const uint8_t* const* blobs) {
        load_mmq(kTypeNvfp4, g_.n_ff_exp);
        load_mmq(kTypeNvfp4, g_.n_embd);
        ExpertBatchBuffers buffers;
        buffers.mmq = &mmq_;
        buffers.stream = stream_;
        buffers.n_embd = g_.n_embd;
        buffers.n_ff = g_.n_ff_exp;
        buffers.x = xn_;
        buffers.pair_row = pair_row_;
        buffers.pair_expert = pair_expert_;
        buffers.bounds = bounds_;
        buffers.host_bounds = h_bounds_;
        buffers.ident = ident_;
        buffers.scales = F(l, "ffn_exp_scale.weight");
        buffers.xq = xq_pairs_;
        buffers.u = u_;
        buffers.d = d_;
        run_expert_batch(buffers, batch, blobs);
    }

    // The second card's pairs are the plan's first: their outputs join the main card's.
    bool take_peer_rows(std::string& err) {
        if (!peer_) return true;
        const float* rows = nullptr;
        int n_pairs = 0;
        if (!peer_->finish(rows, n_pairs, err)) return false;
        if (n_pairs > 0) cudaMemcpyAsync(d_, rows, (size_t) n_pairs * g_.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream_);
        return true;
    }

    // The logits of the last `head_rows` rows.
    bool head(int R, int head_rows, std::string& err) {
        const DevTensor* norm = m_.tensor("output_norm.weight");
        const DevTensor* out = m_.tensor("output.weight");
        if (!norm || !out) {
            err = "the pack has no output head";
            return false;
        }
        const int E = g_.n_embd;
        bk::rms_norm_rows(x_ + (size_t) (R - head_rows) * E, (const float*) norm->ptr, fin_, head_rows, E, g_.rms_eps, stream_);
        gemm(out, fin_, logits_, E, g_.n_vocab, head_rows);
        last_rows_ = head_rows;
        if (dumping()) dump("logits", g_.n_layers, length_ - 1, logits_ + (size_t) (head_rows - 1) * g_.n_vocab, (size_t) g_.n_vocab * sizeof(float));
        return true;
    }

    // Where the session's experts came from and what the host waited for, as the session ends.
    void log_served() const {
        if (!store_) return;
        const ExpertStore::Counts& c = store_->counts();
        const int64_t second = peer_ ? peer_->counts().served : 0;
        const int64_t all = c.card + c.ram + c.file + second;
        if (all == 0) return;
        const double gib = (double) store_->blob_bytes() / (double) (1ull << 30);
        auto share = [&](int64_t n) { return 100.0 * (double) n / (double) all; };
        basalt::log::info("basalt ergo", "experts served: %lld, on the card %.1f%%, copied from RAM %.1f%% (%.1f GiB), read from the file %.1f%% (%.1f GiB); "
                          "waited %.1f s for file reads and %.1f s for the card to reach each layer's routing",
                          (long long) all, share(c.card), share(c.ram), (double) c.ram * gib, share(c.file), (double) c.file * gib,
                          c.file_wait_seconds, card_wait_seconds_);
        if (peer_)
            basalt::log::info("basalt ergo", "second card: computed %.1f%% of the experts, took in %lld", share(second), (long long) peer_->counts().entered);
    }

    // ---- sampling ------------------------------------------------------------------------------------------------------

    bool device_bias(float*& dev, const float* host, std::string& err) {
        const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
        bool ok = true;
        if (dev == nullptr) dev = (float*) take(bytes, ok);
        if (!ok || cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "the logit bias upload failed";
            return false;
        }
        return true;
    }

    bool device_allow(uint32_t*& dev, const uint32_t* host, std::string& err) {
        const size_t words = ((size_t) g_.n_vocab + 31) / 32;
        const size_t bytes = words * sizeof(uint32_t);
        bool ok = true;
        if (dev == nullptr) dev = (uint32_t*) take(bytes, ok);
        if (!ok || cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "the allow-mask upload failed";
            return false;
        }
        return true;
    }

    // The picks of the last `rows` rows of logits (row t of the window is draw counter + t0 + t).
    bool pick(const model::DecodeRequest& r, int t0, int rows, std::string& err) {
        bk::SamplerParams sp;
        if (r.sampling) sp = *r.sampling;
        else sp.greedy = true;
        if (!r.sampling) sp.temperature = 0.f;
        sp.counter += (uint64_t) t0;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        history_len_ = r.history != nullptr ? r.history_len : 0;
        if (history_len_ > 0 && !upload_history(r.history + (size_t) t0 * (size_t) history_len_, rows, err)) return false;
        sampling_ = sp;
        bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, stream_);
        picks_.assign(kWindowRows, 0);
        if (cudaMemcpyAsync(picks_.data(), pick_, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "the pick failed";
            return false;
        }
        return true;
    }

    // the penalties' history of each row of the window
    bool upload_history(const int32_t* history, int rows, std::string& err) {
        const size_t n = (size_t) kWindowRows * history_len_;
        if (d_hist_len_ < n) {
            if (d_hist_) cudaFree(d_hist_);
            d_hist_ = nullptr;
            if (cudaMalloc((void**) &d_hist_, n * sizeof(int32_t)) != cudaSuccess) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return false;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, history, (size_t) rows * history_len_ * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        return true;
    }

    // ---- diagnostics ---------------------------------------------------------------------------------------------------

    bool dumping() const { return !m_.flags().diag_dump.empty(); }

    // --diag-dump: `<dir>/<name>_<layer>_p<first position>.bin`, device floats or host bytes as they are
    void dump(const char* name, int l, int64_t pos0, const float* device, size_t bytes, const void* host = nullptr, size_t host_bytes = 0) {
        std::vector<uint8_t> copy(device ? bytes : 0);
        if (device) {
            cudaStreamSynchronize(stream_);
            cudaMemcpy(copy.data(), device, bytes, cudaMemcpyDeviceToHost);
        }
        const std::string path = m_.flags().diag_dump + "/" + name + "_" + std::to_string(l) + "_p" + std::to_string(pos0) + ".bin";
        if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(device ? copy.data() : host, 1, device ? bytes : host_bytes, f);
            std::fclose(f);
        }
    }

    ErgoModel& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t ids_ready_ = nullptr;
    std::vector<void*> bufs_, pinned_;
    std::unique_ptr<ExpertStore> store_;
    ExpertUsage usage_;                          // how often each expert was used: what the ranked tiers compare
    CardTier card_tier_;                         // the experts the main card keeps
    ExpertProfile profile_;                      // the ranking the start places from and the run saves
    std::unique_ptr<PeerTier> peer_;             // the second card of gpu-mode peer
    bool peer_scaled_ = false;                   // it has the experts' scales
    mmq::Context mmq_;
    std::set<std::pair<int, int64_t>> loaded_;   // the MMQ tiles made ready
    int rows_ = 0;                               // a prompt chunk's rows
    int64_t length_ = 0;                         // positions the state holds
    double card_wait_seconds_ = 0;               // the host's waits for a layer's routing to come back
    std::function<void(int)> after_layer_;       // what a prompt chunk runs as the host passes each layer

    std::vector<void*> k_cache_, v_cache_;       // [layer] fp16 [position][kv_heads][head_dim]
    float *x_ = nullptr, *x2_ = nullptr, *xn_ = nullptr, *branch_ = nullptr, *normed_ = nullptr, *q_ = nullptr, *attn_ = nullptr;
    float *qkv_ = nullptr, *wide_ = nullptr, *scores_ = nullptr, *fin_ = nullptr, *logits_ = nullptr, *lp_ = nullptr;
    uint64_t scores_floats_ = 0;
    void *xq_dense_ = nullptr, *q8_ = nullptr, *xq_pairs_ = nullptr;
    int32_t *row_bounds_ = nullptr, *ident_ = nullptr, *pick_ = nullptr;
    float *router_logits_ = nullptr, *weights_ = nullptr, *u_ = nullptr, *d_ = nullptr;
    int32_t *ids_ = nullptr, *pair_row_ = nullptr, *pair_expert_ = nullptr, *pair_of_ = nullptr, *bounds_ = nullptr;
    float* h_embed_ = nullptr;
    int32_t *h_ids_ = nullptr, *h_pair_row_ = nullptr, *h_pair_expert_ = nullptr, *h_pair_of_ = nullptr, *h_bounds_ = nullptr;
    PairPlan plan_;                              // the layer's routed pairs, experts in the order they are computed
    int32_t *held_ = nullptr, *h_held_ = nullptr;   // [expert] --route-prior's table of the layer: 0 in memory, -1 in the file only
    bool window_ = false;                        // the rows running are a decode window's, not a prompt chunk's

    float *d_bias_ = nullptr, *d_mask_ = nullptr;
    uint32_t* d_allow_ = nullptr;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    bool bias_on_ = false;
    int history_len_ = 0, last_rows_ = 0;
    bk::SamplerParams sampling_;
    std::vector<int32_t> picks_;
};

}  // namespace

uint64_t session_bytes(const Geometry& g, int64_t context) { return kv_bytes(g, context) + forward_bytes(g, context, kMinChunkRows); }

std::unique_ptr<model::ModelSession> make_session(ErgoModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

bool warm_session(model::ModelSession& session, std::string& err) { return static_cast<Session&>(session).warm(err); }

}  // namespace basalt::models::ergo
