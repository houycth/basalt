// src/models/museglimmer/tuning.cpp - Muse Glimmer's startup description of its experiment settings.
#include "models/museglimmer/tuning.hpp"

#include "basalt/kernels/stq_dense.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels::stq_prompt_tuning {

void log_start(int device) {
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    const Settings& ts = settings();
    const StqPromptMode requested = stq_prompt_mode();
    const StqPromptMode effective = stq_prompt_effective_mode();
    const bool ada = major == 8 && minor == 9;
    const char* attn_path =
        ada ? (ts.attn_ada_pipe ? (ts.attn_ada_pipe_set ? "ada cp.async double-buffer" : "ada cp.async double-buffer (default)")
                                : "ada synchronous single-buffer")
            : (major == 12 && minor <= 1 ? "blackwell TMA mbarrier" : "fallback fp16 tensor-core");
    basalt::log::info("basalt museglimmer",
                      "experiments: prompt requested %s -> effective %s (sm_%d%d); attention path %s "
                      "(BASALT_GLIMMER_ATTN_ADA_PIPE=%d); draft tail %lld rows (%s)",
                      stq_prompt_mode_name(requested), stq_prompt_mode_name(effective), major, minor, attn_path,
                      ts.attn_ada_pipe ? 1 : 0, (long long) ts.draft_tail, ts.draft_tail > 0 ? "enabled" : "off");
}

}  // namespace basalt::kernels::stq_prompt_tuning
