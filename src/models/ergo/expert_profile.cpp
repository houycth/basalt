// src/models/ergo/expert_profile.cpp - the expert profile a start places from and the one a run saves.
#include "models/ergo/expert_profile.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

namespace basalt::models::ergo {

void ExpertProfile::open(int n_layers, int n_dense, int n_expert, std::string save_path, double save_minutes,
                         std::string model_path) {
    n_layers_ = n_layers;
    n_dense_ = n_dense;
    n_expert_ = n_expert;
    save_path_ = std::move(save_path);
    model_path_ = std::move(model_path);
    save_minutes_ = save_minutes;
    saved_at_ = Clock::now();
}

bool ExpertProfile::read(const std::string& path, ExpertUsage& usage, std::string& err) {
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes)) {
        err = "cannot read the expert profile " + path;
        return false;
    }
    int64_t slots = 0;
    if (!core::read_expert_profile(core::FileRange(path, 0, bytes), n_layers_, n_expert_, ranked_, slots, err)) return false;
    const std::vector<int> keys = ranked_keys();
    for (size_t rank = 0; rank < keys.size(); ++rank) usage.seed(keys[rank], (int64_t) rank);
    basalt::log::info("basalt ergo", "expert profile %s: %zu experts ranked", path.c_str(), keys.size());
    return true;
}

bool ExpertProfile::warm(ExpertStore& store, PeerTier* peer, CardTier& card, cudaStream_t stream, std::string& err) {
    if (ranked_.empty()) return true;
    const Clock::time_point started = Clock::now();
    WarmPlan plan;
    plan.build(ranked_keys(), {peer ? peer->slots() : 0, card.slots(), store.ram_capacity()}, n_expert_, ExpertStore::kBatch);
    int64_t done = 0;
    for (const WarmPlan::Step& step : plan.steps()) {
        core::progress_at("bringing in the profile's experts", done);
        core::progress_beat();
        if (!bring(step, plan.experts().data() + step.first, store, peer, card, stream, err)) return false;
        done += step.count;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "the profile's experts did not reach the card";
        return false;
    }
    store.clear_counts();
    basalt::log::info("basalt ergo", "the profile's experts are in: %d on the second card, %d kept on the card, %d in RAM, %.1f s",
                      peer ? peer->kept() : 0, card.kept(), plan.count(WarmPlan::Target::Ram),
                      std::chrono::duration<double>(Clock::now() - started).count());
    return true;
}

bool ExpertProfile::due() const {
    return !save_path_.empty() && save_minutes_ > 0 && std::chrono::duration<double>(Clock::now() - saved_at_).count() >= save_minutes_ * 60.0;
}

void ExpertProfile::save(const ExpertUsage& usage, const PeerTier* peer, const CardTier& card, const char* why) {
    if (save_path_.empty()) return;
    saved_at_ = Clock::now();
    const size_t all = (size_t) n_layers_ * (size_t) n_expert_;
    std::vector<uint8_t> resident(all, 0);
    std::vector<double> heat(all, 0.0);
    bool used = false;
    for (int layer = 0; layer < n_layers_ - n_dense_; ++layer) {
        for (int expert = 0; expert < n_expert_; ++expert) {
            const size_t i = (size_t) (layer + n_dense_) * (size_t) n_expert_ + (size_t) expert;
            resident[i] = (peer && peer->has(layer, expert)) || card.has(layer, expert);
            heat[i] = (double) usage.uses(layer * n_expert_ + expert);
            used = used || heat[i] > 0;
        }
    }
    if (!used) return;
    std::string err;
    if (core::write_expert_profile(save_path_, model_path_, n_layers_, n_expert_,
                                   core::rank_learned_profile(n_layers_, n_expert_, resident, heat, ranked_), err))
        basalt::log::info("basalt ergo", "expert profile saved to %s (%s)", save_path_.c_str(), why);
    else
        basalt::log::warn("basalt ergo", "the expert profile was not saved: %s", err.c_str());
}

// The profile's experts as the tiers' keys (routed layer * n_expert + expert), the most used first.
std::vector<int> ExpertProfile::ranked_keys() const {
    std::vector<int> keys;
    keys.reserve(ranked_.size());
    for (const auto& [layer, expert] : ranked_)
        if (layer >= n_dense_) keys.push_back((layer - n_dense_) * n_expert_ + expert);
    return keys;
}

bool ExpertProfile::bring(const WarmPlan::Step& step, const int32_t* experts, ExpertStore& store, PeerTier* peer, CardTier& card, cudaStream_t stream,
                          std::string& err) {
    if (step.target == WarmPlan::Target::Card) {
        const uint8_t* blobs[ExpertStore::kBatch];
        if (!store.acquire(step.layer, experts, step.count, stream, blobs, err)) return false;
        for (int i = 0; i < step.count; ++i) card.place(step.layer, experts[i]);
        return true;
    }
    if (!store.fetch(step.layer, experts, step.count, err)) return false;
    if (step.target == WarmPlan::Target::Peer) {
        peer->place(step.layer, experts, step.count);
        peer->settle();
    }
    return true;
}

}  // namespace basalt::models::ergo
