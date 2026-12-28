// src/models/ergo/expert_profile.hpp - the expert profile of a start (the format of data/profiles, core/expert_cache.hpp):
// a ranking of the experts by use. The one a start places from seeds the ranked tiers and brings their experts in before
// the first request; the one a run saves ranks the experts its cards ended with first, then the rest by this run's uses.
#pragma once

#include "models/ergo/card_tier.hpp"
#include "models/ergo/expert_store.hpp"
#include "models/ergo/expert_usage.hpp"
#include "models/ergo/peer_tier.hpp"
#include "models/ergo/warm_plan.hpp"

#include <cuda_runtime.h>

#include "basalt/platform/clock.hpp"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::ergo {

class ExpertProfile {
public:
    /// The model's layers, the first `n_dense` of them without experts. A run saves to `save_path` (empty: nowhere)
    /// when `save` is called, which `due` asks for every `save_minutes` (0: never).
    void open(int n_layers, int n_dense, int n_expert, std::string save_path, double save_minutes,
              std::string model_path = {});
    /// Reads the profile at `path` and seeds `usage` with its ranking.
    bool read(const std::string& path, ExpertUsage& usage, std::string& err);
    /// Brings the profile's experts in (warm_plan.hpp): to the second card (`peer`, null without one), to the main
    /// card's kept slots, to RAM. Nothing without a profile.
    bool warm(ExpertStore& store, PeerTier* peer, CardTier& card, cudaStream_t stream, std::string& err);
    bool due() const;
    /// Saves the run's ranking; `why` goes to the log. Nothing without a save path or before any expert was used.
    void save(const ExpertUsage& usage, const PeerTier* peer, const CardTier& card, const char* why);

private:
    using Clock = std::chrono::steady_clock;

    std::vector<int> ranked_keys() const;
    bool bring(const WarmPlan::Step& step, const int32_t* experts, ExpertStore& store, PeerTier* peer, CardTier& card, cudaStream_t stream,
               std::string& err);

    int n_layers_ = 0, n_dense_ = 0, n_expert_ = 0;
    std::string save_path_;
    std::string model_path_;   ///< the model file the save path must not overwrite
    double save_minutes_ = 0;
    Clock::time_point saved_at_ = Clock::now();
    std::vector<std::pair<int32_t, int32_t>> ranked_;   // (layer, expert) as read, the most used first
};

}  // namespace basalt::models::ergo
