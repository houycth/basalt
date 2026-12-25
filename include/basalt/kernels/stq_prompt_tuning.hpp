// include/basalt/kernels/stq_prompt_tuning.hpp - dense STQ prompt experiment switches, read once from the process environment.
//
// The switches default to the pre-optimization behaviour and are read once (as the model starts, or lazily by a
// standalone kernel test). Invalid values throw with the variable and its legal values so a start fails at once.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace basalt::kernels::stq_prompt_tuning {

enum class PromptChoice : int { Default = 0, Fp16 = 1, Fp16Acc = 2, I8 = 3, Fp8 = 4 };

struct Settings {
    PromptChoice prompt = PromptChoice::Default;   ///< BASALT_GLIMMER_STQ_PROMPT (unset: per-card default)
    bool prompt_set = false;
    // O3 Ada attention double-buffer. The 2026-12-24 quality/bitwise/vision validation enabled it as the sm_89
    // default; BASALT_GLIMMER_ATTN_ADA_PIPE=0 keeps the old synchronous kernel, =1 forces it. Non-Ada paths ignore it.
    bool attn_ada_pipe = true;
    bool attn_ada_pipe_set = false;
    int64_t draft_tail = 0;                        ///< BASALT_GLIMMER_DRAFT_TAIL=<rows> (0: off)
};

inline const char* env_text(const char* name) { return std::getenv(name); }

inline int64_t parse_nonneg_int(const char* name, const char* raw) {
    const std::string s = raw ? raw : "";
    if (s.empty() || s.size() > 18)
        throw std::invalid_argument(std::string(name) + "='" + s + "': expected a non-negative integer (e.g. 0 or 4096)");
    int64_t v = 0;
    for (const char c : s) {
        if (c < '0' || c > '9')
            throw std::invalid_argument(std::string(name) + "='" + s + "': expected a non-negative integer (e.g. 0 or 4096)");
        v = v * 10 + (c - '0');
    }
    if (v < 0 || v > std::numeric_limits<int>::max())
        throw std::invalid_argument(std::string(name) + "='" + s + "': value outside 0.." +
                                    std::to_string(std::numeric_limits<int>::max()));
    return v;
}

inline Settings parse_settings() {
    Settings s;
    if (const char* p = env_text("BASALT_GLIMMER_STQ_PROMPT")) {
        s.prompt_set = true;
        const std::string v = p;
        if (v == "fp16") s.prompt = PromptChoice::Fp16;
        else if (v == "fp16acc") s.prompt = PromptChoice::Fp16Acc;
        else if (v == "i8") s.prompt = PromptChoice::I8;
        else if (v == "fp8") s.prompt = PromptChoice::Fp8;
        else
            throw std::invalid_argument("BASALT_GLIMMER_STQ_PROMPT='" + v +
                                        "': expected one of fp16, fp16acc, i8, fp8");
    }
    if (const char* a = env_text("BASALT_GLIMMER_ATTN_ADA_PIPE")) {
        const std::string v = a;
        s.attn_ada_pipe_set = true;
        if (v == "0") s.attn_ada_pipe = false;
        else if (v == "1") s.attn_ada_pipe = true;
        else
            throw std::invalid_argument("BASALT_GLIMMER_ATTN_ADA_PIPE='" + v + "': expected 0 or 1");
    }
    if (const char* d = env_text("BASALT_GLIMMER_DRAFT_TAIL"))
        s.draft_tail = parse_nonneg_int("BASALT_GLIMMER_DRAFT_TAIL", d);
    return s;
}

/// The process settings, parsed once (function-local static; thread-safe initialization).
inline const Settings& settings() {
    static const Settings s = parse_settings();
    return s;
}

/// Force the parse now (startup validation).
inline void validate() { (void) settings(); }

/// O4 decision for one prompt-path chunk of a request: whether the chunk ends more than `tail` rows before the known
/// prompt end. `rows_after < 0` (unknown) never skips. When total_tokens > 0 and this read's stop is earlier than that
/// whole prompt's end, it is a middle checkpoint read: never skip. `t0` is the chunk's first row inside the request.
inline bool draft_tail_skip_chunk(int64_t tail, int64_t n_tokens, int64_t t0, int n, int64_t rows_after,
                                  int64_t total_tokens) {
    if (tail <= 0 || rows_after < 0) return false;
    const int64_t left = n_tokens - (t0 + n);
    if (left < 0) return false;
    int64_t dist = left + rows_after;
    if (total_tokens > 0) {
        const int64_t read_stop = n_tokens + rows_after;
        if (read_stop + 1 < total_tokens) return false;   // checkpoints before the prompt end stay baseline
        dist = std::max(dist, total_tokens - (t0 + n));
    }
    return dist > tail;
}

/// Logs the resolved prompt mode and attention path at model start (implemented by the model).
void log_start(int device);

}  // namespace basalt::kernels::stq_prompt_tuning
