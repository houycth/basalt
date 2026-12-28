// src/models/ergo/expert_store.hpp - where Ergo's routed experts are while a layer runs: the pack file holds them all,
// page-locked RAM caches the ones read from it, and the card's slots cache the ones copied up from RAM. The card
// computes every expert, so a batch of them is brought to the card's slots: its file experts are read into RAM (a later
// batch's while the card works on this one), then copied up. Both caches give way least recently used first.
#pragma once

#include "basalt/core/file_reads.hpp"
#include "models/ergo/slot_lru.hpp"

#include <cuda_runtime.h>

#include "basalt/platform/clock.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::ergo {

struct ExpertStoreSpec {
    std::string path;                      ///< the pack
    int fd = -1;                           ///< a descriptor of it
    int n_expert = 0;                      ///< experts per layer
    uint64_t blob_bytes = 0;               ///< one expert
    std::vector<uint64_t> layer_offsets;   ///< [MoE layer] file offset of its expert 0; the others follow back to back
    int device_slots = 0;                  ///< experts the card keeps
    int ram_places = 0;                    ///< the most experts RAM keeps; the tier grows to it as experts are read
    bool portable = false;                 ///< the RAM places are page-locked for every card, not the main one alone
};

class ExpertStore {
public:
    static constexpr int kBatch = 8;            ///< the most experts one acquire brings to the card
    static constexpr int kSegmentPlaces = 32;   ///< RAM places added at a time

    enum class Home { Card, Ram, File };
    /// The experts served so far by where they were found.
    struct Counts {
        int64_t card = 0, ram = 0, file = 0;
        double file_wait_seconds = 0;   ///< the time acquires waited for file reads
    };

    ExpertStore() = default;
    ~ExpertStore();
    ExpertStore(const ExpertStore&) = delete;
    ExpertStore& operator=(const ExpertStore&) = delete;

    bool open(ExpertStoreSpec spec, std::string& err);
    /// The nearest place (layer, expert) is in now.
    Home home(int layer, int expert) const;
    /// Starts bringing a batch (at most kBatch experts of one layer) to RAM: those only the file has start reading. The
    /// next acquire must name the same batch.
    bool read_ahead(int layer, const int32_t* experts, int n, std::string& err);
    /// The batch on the card: blobs[i] is expert i's device blob, valid until the next acquire. Waits for the batch's
    /// file reads and queues its copies to the card on `stream`, which every acquire must share.
    bool acquire(int layer, const int32_t* experts, int n, cudaStream_t stream, const uint8_t** blobs, std::string& err);

    /// Brings a batch (at most kBatch experts of one layer) to RAM and waits for it; the card is not touched.
    bool fetch(int layer, const int32_t* experts, int n, std::string& err);
    /// The card slot of (layer, expert) stays its own until `drop`, whatever else the card's slots give way to; false
    /// when the card does not have the expert. At most device_slots() - kBatch experts may be kept.
    bool keep(int layer, int expert);
    void drop(int layer, int expert);

    /// The bytes of (layer, expert) in RAM, kept where they are until `release_place(place)`; null when RAM does not
    /// have the expert, or when one more place lent out would leave the store's own batches short of places.
    const uint8_t* hold_place(int layer, int expert, int& place);
    void release_place(int place) {
        ram_.release(place);
        --lent_;
    }

    const Counts& counts() const { return counts_; }
    /// The counts start again (what a warm-up brought in was not served to anyone).
    void clear_counts() { counts_ = {}; }
    /// The most experts RAM may come to keep.
    int ram_capacity() const { return spec_.ram_places; }
    int device_slots() const { return card_.slots(); }
    uint64_t device_bytes() const { return (uint64_t) card_.slots() * spec_.blob_bytes; }
    int ram_places() const { return ram_.slots(); }
    uint64_t blob_bytes() const { return spec_.blob_bytes; }

private:
    uint64_t key_of(int layer, int expert) const { return (uint64_t) layer * (uint64_t) spec_.n_expert + (uint64_t) expert; }
    bool wait_reads(std::string& err);
    uint8_t* place_ptr(int place) const;
    bool staged(int layer, const int32_t* experts, int n) const;
    void hold_ram_residents(int layer, const int32_t* experts, int n);
    bool start_file_reads(int layer, const int32_t* experts, int n, std::string& err);
    int claim_place(uint64_t key, std::string& err);
    bool grow_ram();
    void release_uploaded(bool wait);
    void release_card_holds();
    void hold_card_residents(int layer, const int32_t* experts, int n, const uint8_t** blobs);
    bool upload_missing(int layer, const int32_t* experts, int n, cudaStream_t stream, const uint8_t** blobs, std::string& err);

    ExpertStoreSpec spec_;
    SlotLru card_, ram_;
    uint8_t* arena_ = nullptr;               ///< the card's slots
    std::vector<uint8_t*> segments_;         ///< page-locked RAM, kSegmentPlaces places each
    core::FileReads reads_;
    int staged_layer_ = -1;
    int lent_ = 0;                              // places held through hold_place
    std::vector<int32_t> staged_experts_;    ///< the batch read_ahead prepared
    std::vector<int> incoming_;              ///< RAM places held for the staged batch
    std::vector<int> uploading_;             ///< RAM places a queued copy to the card still reads
    std::vector<int> card_held_;             ///< the card slots of the last acquired batch
    cudaEvent_t uploaded_ = nullptr;         ///< behind the last acquire's copies
    Counts counts_;
};

}  // namespace basalt::models::ergo
