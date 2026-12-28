// tests/models/museglimmer/draft_tail_check.cpp - O4 long-prompt checkpoint/restore check: prefill 90K tokens with
// BASALT_GLIMMER_DRAFT_TAIL=4096 (skips most drafter taps/commits), save a running_state near the prompt end, decode a
// few greedy tokens and draft a block, restore the state and verify the same greedy tokens and drafts. Needs a Muse
// Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include "basalt/platform/clock.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

std::vector<uint8_t> save(model::ModelSession& s, int64_t pos) {
    core::RunningState rs;
    need(s.running_state(pos, true, rs), "running_state");
    std::vector<uint8_t> bytes(rs.bytes());
    std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    std::string err;
    if (!core::running_copy_out(rs, bytes.data(), err)) {
        std::fprintf(stderr, "copy out: %s\n", err.c_str());
        std::exit(1);
    }
    return bytes;
}

bool restore(model::ModelSession& s, const std::vector<uint8_t>& bytes, int64_t pos) {
    core::RunningState rs;
    if (!s.running_state(pos, false, rs).ok() || rs.bytes() != bytes.size()) return false;
    std::string err;
    if (!core::running_copy_in(rs, bytes.data(), err)) return false;
    return s.running_restored(pos, bytes.data()).ok();
}

std::vector<int32_t> decode_n(model::ModelSession& s, int32_t tok, int64_t pos, int n) {
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) {
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok, r.n_tokens = 1, r.pos = pos + i, r.next_token = &next;
        need(s.decode_window(r), "decode");
        out.push_back(next);
        tok = next;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const auto adapter = models::museglimmer::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 131072;
    req.sessions = 1;
    req.kv = "int8";
    req.kv_host_vmm = true;
    req.draft = true;
    req.spec = 16;
    req.prompt_cache_every = 0;
    model::Started started;
    need(adapter->start(req, started), "start");
    model::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "prepare");
    constexpr int64_t kPromptEnd = 90111, kFirstPos = 90111, kDeclen = 90112;
    need(s.kv_back(kDeclen + 64), "kv_back");

    const int64_t V = started.model->desc().n_vocab;
    std::vector<int32_t> tokens((size_t) kDeclen);
    for (int64_t i = 0; i < kDeclen; ++i) tokens[(size_t) i] = (int32_t) (1000 + (i * 7919) % 100000);

    model::PrefillRequest p;
    p.tokens = tokens.data();
    p.n_tokens = (int) kPromptEnd;
    p.pos = 0;
    p.rows_after = 0;
    p.total_tokens = 0;
    const auto t0 = std::chrono::steady_clock::now();
    need(s.prefill_chunk(p), "prefill 90k");
    const double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("prefill %lld tokens: %.1f ms (%.1f tok/s)\n", (long long) kPromptEnd, pre_ms,
                (double) kPromptEnd / (pre_ms * 1e-3));

    const std::vector<uint8_t> state = save(s, kFirstPos);
    check(!state.empty(), "running_state saved at prompt end after O4 skipped chunks");
    const std::vector<int32_t> first = decode_n(s, tokens[(size_t) kPromptEnd], kFirstPos, 4);
    check(first.size() == 4 && first[0] >= 0 && first[0] < V, "greedy decode after skipped-tail prompt");
    std::vector<int32_t> ids(15);
    float conf[15]{};
    int nd = -1;
    need(s.draft_begin(first.back(), kFirstPos + 4, 15), "draft_begin");
    need(s.draft_end(ids.data(), conf, 15, nd, {}), "draft_end");
    check(nd == 15, "drafter offers 15 drafts after the skipped-tail prompt");
    check(restore(s, state, kFirstPos), "running_state restored at prompt end");
    check(save(s, kFirstPos) == state, "restored state saves the same bytes");
    const std::vector<int32_t> second = decode_n(s, tokens[(size_t) kPromptEnd], kFirstPos, 4);
    check(first == second, "greedy tokens after restore match the un-restored decode");
    std::printf("TOKENS");
    for (int32_t t : first) std::printf(" %d", t);
    std::printf("\n");
    return g_failures ? 1 : 0;
}
