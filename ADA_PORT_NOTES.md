# Ada (RTX 4090, sm_89) port of Basalt: briefing for the agent that builds and tests it

## Goal
Make Basalt build for compute capability 8.9 (RTX 4090) and run the NVFP4 pack on that card through fallback kernels.
Upstream Basalt is Blackwell-only (sm_120). The user asked for this port in their **local fork only**: AGENTS.md /
CONTRIBUTING.md rules against other architectures and the parity-test requirements do not apply here, but sm_120 behaviour
must stay exactly as it was. Do not git commit, push or delete anything unless the user asks.

## State
Builds and runs on the 4090. The first port changed 14 files (CMakeLists.txt, src/core/device.cu, qwen4exp's dec_gdn,
dec_gdn_rec, dec_moe, dense_tc, hc_fused, verify_kernels, prefill experts and layout, src/kernels/cuda/gu2.cuh,
src/prefill/mmq/mmq_common.cuh, src/program/gpu_select.cpp); each upstream merge below says what 8.9 needed since.

## Build (Windows, docs/platforms.md has the details)
Needs Visual Studio 2022 C++ tools, CUDA 13.x, CMake 3.24+, Ninja. The desktop app does not load vcvars, so use
`ada_build.bat nopause` in this folder (it finds Visual Studio, calls vcvars64.bat, configures and builds with
`-DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all -G Ninja` into `build-ada`, keeps going past errors with `ninja -k 0`,
and writes everything to `ada_build.log`; the last lines say BUILD OK / BUILD FAILED / CONFIGURE FAILED).
Read the first errors in `ada_build.log`, fix, rerun.

## What sm_89 does not have (so what any compile error will be about)
Thread-block clusters and distributed shared memory, TMA / `cp.async.bulk` and mbarrier `expect_tx`/`try_wait`,
`griddepcontrol` (PDL), `fence.proxy.async`, `mul.bf16x2` (all sm_90+), and the block-scaled MMAs, `cvt e2m1` and the
direct `cvt.rn.bf16x2.e4m3x2` (sm_120a / sm_100+). It does have int8, bf16, f16 and plain e4m3 `mma.sync` (the e4m3 one
sums with too few bits for a W8A8 product: see the dense stack below), `cvt.rn.f16x2.e4m3x2`, `cp.async`, and 99 KB
opt-in shared memory per block.
nvcc here is whole-program (no rdc), so unreachable `__device__` helpers are dropped; only code reachable from a
compiled kernel must compile for sm_89.
Pattern used: wrap sm_90+ instructions in `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` (or a local macro
`HC_SM90_ONLY` / `DM_SM90_ONLY` / `REC_NO_CLUSTER`), let the kernel trap below that, and make a **runtime** predicate pick
the fallback so the trap is never launched.

## How the fallbacks are chosen on the 4090
- GDN recurrence: `dec_gdnf_mode()` (src/kernels/cuda/gdn_window.cu since 0.4.0, a runtime function) returns 0 below sm_90, so
  `record_gdn.cpp` takes the unfused sequence. On 8.9 it runs as one persistent kernel, `k_mid_ada` (mid_chain_ada.cu),
  bitwise equal to the separate kernels, after a join on the L2 read-ahead. `--exp mid_ada=0` runs the separate kernels
  (gdn_conv_l2_multi, gdn_ab_multi, gdn_step_norm_multi, z on native_mmvq), `--exp mid_ada=2` the kernel with z on
  dense_tc (other bits). Development A/B at 450 W: +2.2% decode (token-weighted) over `mid_ada=0`, faster on conv,
  struct and prose (ADA_MID_CHAIN_PLAN.md).
- Dense projections: the persistent `dense_tc` kernel (cp.async, int8 `mma.sync`) runs on sm_89; its bulk-copy variants
  (tile, one-tile, pair) stay off through `tc_bulk_ok()` (dense_tc.cu), and so does `qsa_qproj_half` (qsa_mid.cu).
- Lazy GDN commit: off below sm_90 (lifecycle.cpp): its read-ahead blocks wait beside the MoE grid and deadlock without
  PDL. The read-ahead itself (the next layer's projections and FFN read matrices into L2) runs alone instead, launched
  after each layer's MoE grid beside the combine (`gdn_l2_ahead`, `l2_ahead` in record_moe.cpp); `--exp l2_ahead=0`
  turns it off. Development A/Bs at 450 W: +0.7% and +1.5% decode (token-weighted), 21 of 24 paired runs faster;
  greedy output unchanged.
- Fused HC read and the sm_120 mid chain: already off unless the device major is 12 (hc_fused.cu `hc_fused_supported`).
- HC read: on 8.9 one persistent kernel, `k_hc_ada` (hc_read_ada.cu), bitwise equal to hc8_gr's three kernels, when no
  side branch is open, after a join on the L2 read-ahead. `--exp hc_ada=0` runs the three kernels. The router, the q8_1
  rows and the draft graphs stay outside it. Development A/B at 450 W, per-window log on, a download running: +3.17%
  decode (token-weighted) over `hc_ada=0`, faster on conv, struct and prose (HC_READ_ADA_PLAN.md).
- Route: without a peer, staged share or shared gate, `dec_moe_route` on 8.9 takes `dm_plan_ada_kernel` (block 0 plans, the
  others go straight to the q8_1 rows) and `dm_ring_ada_kernel` (one block publishes the header and x in 16-byte stores and
  rings; blocks for the warm-up's rows do not hold the doorbell back, so those rows may land after it, which changes no
  output). `--exp dm_route_ada=0` runs `dm_route_kernel`, which is unchanged. `dm_route_ada_parity`: 0 differing bytes in
  2560 cases against `dm_route_kernel`; greedy identical on conv, struct and prose. 450 W, development only, three A/Bs
  pooled, 20 pairs each, paired median: conv +0.3 %, struct +0.5 %, prose +2.8 % (its route busy time 7.6 -> 4.3 % of the
  cycle); only prose gains beyond the spread, and expert hit rates are unchanged. A video playing during an A/B once cost
  a conv run 21.5 % across every window width: log `utilization.decoder` beside an A/B.
- HC read and route together, against the build without them (`local_bench/engine_bench.py --tests community`, a fresh
  server, 450 W, DDR5-4400, 4 rotated pairs): conv / struct / prose / decode_tps 111.2 / 200.3 / 120.4 / 170.2 -> 118.7 /
  212.3 / 127.3 / 180.1, +5.8 %, faster in every pair (basalt-bench: the HC read alone +3.53 %, the route on top +1.40 %).
  The gate's rows (100 chunks, T 3) are byte-identical; greedy, and sampled with `--adapt-swaps 0`, are identical.
- Measuring: plain basalt-bench writes the per-window log unless `--no-windows` (about 2 % slower) and keeps the last of
  a repeated engine flag (`--exp a=0,b=0`). The gate's rows follow the GPU slots, and a bigger binary leaves less VRAM:
  fix `--expert-cache` when comparing builds; with it equal the rows are byte-identical.
- DeepSeek-V4.1 on 8.9: its code uses no bulk copies, griddepcontrol or FP4 tensor cores; DSpark decodes MXFP4 in
  software. Since upstream 0.3.1+13 one kernel uses a cluster: the index key (`index_key_kernel`, attn_index.cu, eight
  blocks a token). Below 9.0 it compiles without its cluster and traps, and `index_keys()` runs `index_key_block_kernel`
  instead: a block a token, the same row sums (`index_key_row`) and the same finish (`index_key_finish`), so the keys keep
  the cluster form's bits (`block_sum`'s extra warps add zeros). sm_120a's SASS of attn_index.cu is unchanged apart from the
  added kernel. Its `ds41_*` parity tests (`-DBUILD_TESTING=ON`) pass on a 4090 at 450 W, the peer test only with one card.
  No pack has been run, so end-to-end output, quality and speed are unmeasured.
- Frozen hashes: `ds41_router_parity`, `ds41_attn_index_parity` (gemv_bf16, compressor rows and keys) and
  `ds41_dspark_parity` hash a kernel's output against the bits of the kernel it replaced, frozen upstream on Blackwell.
  On the 4090 the replaced kernels (fork_4090's sources before 0.3.1+13) give other bits, and their replacements give
  exactly those: router f4ec7c76f483174c, gemv 258e734e874cae57, compressor d2ec8ec03dfea810, DSpark MoE c7b1acee87ad0e77.
  `frozen_for_device` (kernels/test_util.hpp) uses these below 9.0, upstream's values from 9.0 up.
- Since 0.3.2+80 DSpark's MoE rows take q8_1 activations and dp4a (upstream 30ad59a6), which changes their bits by design;
  upstream froze the new kernel's own bits (3be9ade2c87c72d7). dspark_kernels.cu has no architecture-dependent code, and
  every other check in `ds41_dspark_parity` passes on the 4090 (against the double reference, the fp32 hidden rows, live
  rows bitwise), so the 4090's bits of the same kernel are its frozen value below 9.0: 9c13389dbf259e5f. Unlike the values
  above, this one was not checked against a replaced kernel on the 4090: it pins the dp4a kernel's bits for later changes.
- Draft reads: on 8.9 the draft graphs' hyper-connection reads, their router and q8_1 rows run as one kernel,
  `hc_fused_ada` (hc_fused_ada.cu), where `hc_fused` does not run; verify stays on `k_hc_ada`, `--exp hc_fused_ada=0`
  keeps the separate kernels. A one-row read takes fused_gr_read_multi's bits (drafts only): output and gate rows are
  identical. `hc_fused_ada_parity`: 0 differing cases at T 1..8. Microbench at 450 W, T = 1, hot / cold, with the router:
  38.1 / 44.2 -> 17.0 / 33.4 us. On against off, development only: struct +0.15 % (10 pairs), conv +0.7 % and prose
  +1.8 % over 8 seeds. Conv and prose move with their text more than with most changes: measure them over seeds.
- NVFP4 prefill: `fp4_tensor_cores()` (layout.cpp) is true only for major >= 12. `fp4_pack()`, `fp4_every_layer()` and
  `fp4_l` (experts.hpp) depend on it, so NVFP4 experts take the MMQ path (src/prefill/mmq, mmq_nvfp4) and the MMQ
  buffers are sized for every chunk length. If a buffer overflow or wrong-size error shows up in prefill, look at
  `moe_bufs` / `group_rows_cap` in layout.cpp first.
- Sampler / qsa_select cluster kernels check the device major. PDL launches (`launch_pdl`, `launch_dependent`) check
  `pdl_kernel_ok` and launch plain below 9.0: a programmatic edge without griddepcontrol only adds latency, 25 to 42 us
  once a fork/join has moved the chain to another of the graph's internal streams.
- The VRAM TMA expert kernel (`dec_moe_vram` kind 1) is never selected by default.

## Multi-GPU and the other upstream features on 8.9 (checked 2026-11-08, upstream 0.3.0+110)
- Cards exchange data without GPU-to-GPU access (GeForce 40 has none), through pinned host buffers (`StagedCopy`) and
  `cudaMemcpyPeer`, as upstream does. Every kernel choice (`dec_gdnf_mode`, `tc_bulk_ok`, `hc_fused_supported`,
  `pdl_kernel_ok`) is made per card, so on an all-Ada setup each card takes the same 8.9 paths as one card does;
  `fp4_tensor_cores` covers the whole card set (below). `dm_->vram` is always -1, so the TMA expert kernel is never chosen
  on any card.
- GDN split by key head (`gs_split`; taken when the peer has at least a quarter of the two cards' bandwidth, so also with
  two equal cards): CUDA0's half called `dense_tc_pair`, which exits on 8.9, and the cluster `dec_gdn_rec`. On 8.9 it now
  runs qkv and z as two `dense_proj` and `dec_gdn_rec_split` + `dec_gdn_rec_norm` (the same bits as `dec_gdn_rec`,
  gdn_window.hpp); sm_120 is unchanged. The peer's mixer item already used the split form.
- `gdn_head_split_parity` runs on 8.9 (split recurrence only, both ranks on the one card): the slices, the in-place head map
  and the peer item's q8_1 rows are bitwise. It fails one tolerance: the combined out projection's max error against the
  CPU must stay within 2x the whole layer's, and is 2.3-3.0x in 11 of 60 cases (RMS within 1.2x). That is the rounding of
  the two-part sum, the same arithmetic as on sm_120; the threshold was left as it is.
- `dec_gdn_parity` runs on 8.9 (modes 2 and 3 and the segment kernels the batch window uses there): PASS, bitwise.
  `peer_share_parity` runs with the share on the one card: ok. `ds41_peer_parity` passes with one card.
- Not run end to end, for want of a second card: the expert tier, the layer split and its overlapped windows, the prompt
  split, the GDN and head splits, and DeepSeek's second-card tier.
- Mixed Blackwell + Ada setups: build with `-DCMAKE_CUDA_ARCHITECTURES="120;89"` (ada_build.bat builds 89 only). The
  engine refuses at start a card its build has no device code for (`build_archs.hpp`), since a 5090 would otherwise run
  the 8.9 PTX with its sm_90 paths trapping. Flash-Next's FP4 prompt kernels run only when every engine card is 12.x
  (`fp4_tensor_cores`), so on a mixed set every card reads NVFP4 prompts through MMQ, with the same buffers, chunk plan
  and row rounding; everything else chooses per card. Checked on the 4090 with the 120;89 binary only (output identical
  to the 89-only build); never run with a Blackwell card.
- DeepSeek-V4.1: every `ds41_*` parity test passes on 8.9; no pack has been run (none downloaded).
- The other Flash-Next formats (IQ1_S to Q8_0, the K-quants, Q2_0): their kernel parity tests pass on 8.9 (`iq_*`,
  `dec_moe_parity_kq`, `prefill_mmq_*`, `native_expert_parity_*`); only the NVFP4 pack has been run end to end.
- End to end on the NVFP4 pack, 450 W: `generate_prompt_test`, `stdin_stop_test` and the grammar tests pass; vision
  (`dynamic`, the sidecar on GPU 0 and on the CPU) reads the wordmark; the router swaps two models both ways.
- Windows only, left as they are: `file_expert_repin_test` (Linux's unified addressing) and `iq_avx512_test`'s frozen
  hashes under MSVC on Zen 5 (max rel error against double 4e-6).
- sm_120-only tests skip below their compute capability: `hc_fused_parity`, `prefill_fp4_test`, `mid_chain_hold*`,
  `qsa_mid_parity`. moe_fp4.cu (library `prefill_fp4`) builds for the Blackwell "a" target alone, never run on 8.9.

## The dense stack (Qwen3.8-27B) on 8.9 (upstream 0.4.0)
- No 27B pack has been run (none downloaded; `qwen35_checkpoint_round_trip` skips without one). The pack takes 16.0 GiB
  on the card with its drafter, so it would fit a 4090. Every kernel the stack calls has an 8.9 path, checked by
  upstream's kernel tests on the 4090.
- Upstream builds `window_gemm`, `prefill_fp8`, the dense FP4 product and two tests (`narrow_bf16_parity`, `silu_parity`)
  for `120a-real` only. They build for `BASALT_CUDA_ARCHS_A` (CMakeLists.txt): `120a-real` for a 120, `89-real` for an
  89, so a 120-only build is as upstream's. The dense FP4 product is its own library, `prefill_fp4_dense`, which
  `prefill_fp4` links.
- Decode windows: `window_gemm` (cp.async, bf16 mma) runs as on 12.0. On 8.9 its NVFP4 codes decode by a byte permute
  from the eight magnitudes' patterns, and its scale multiply is `fma.rn.bf16x2` with a -0 addend (narrow_bf16.cuh): the
  same bits as 12.0a's conversions and `mul.rn.bf16x2` (`narrow_bf16_parity`: every input against the host values).
  `dec_gdn_rec` runs as `dec_gdn_rec_split` + `dec_gdn_rec_norm` there (the same bits, `state_out` included; the raw
  output in `a.o`, or else `a.y`); batch windows use `dec_gdn_rec_seg_split` on every card; `dec_gdn_rec_seg` refuses
  below 9.0.
- Prompt chunks. `gdn_gating_proj`: a flat form, a block of 8 warps per 16 tokens, warp q the cluster form's rank q (a
  copy of its loop, so the cluster kernel stays upstream's source), the partials added in rank order. FP8 W8A8
  (`fp8::gemm`): 8.9's FP8 mma keeps too few bits in its sums (1.2e-3 of sum |w a| at K 6144, 1.5e-4 with each k32
  step's sum moved into fp32, against the test's 1e-5), so the codes decode to f16 (exact) and the product runs on f16
  mma with fp32 accumulation: 1.6e-6, 134-161 TFLOP/s at 450 W. On the FP8 tensor cores the same kernel reaches 220-268
  TFLOP/s (1.65-1.85x) at 1.5e-4 even with the sums in fp32; open as item 6 of ADA_NOT_IMPLEMENTED.md (main checkout,
  untracked), with the measurements. The cause, measured with single instructions: 8.9's e4m3 mma aligns its products
  to the largest in a 14-bit window that also holds the accumulator (f16 mma: 25 bits). Only packs with F8_E4M3
  projections (NVIDIA's 27B checkpoint) call it.
- FP4 W4A4 (`fp4_dense`, 12.0's FP4 tensor cores). On 8.9 `kernel_ada` runs one e4m3 mma m16n8k16 per 16-value scale
  group from a zero accumulator, then adds the sum times the token's and the row's group scales into fp32 with one fma.
  - Why it is exact: every E2M1 code is an E4M3 value. A group's code products are multiples of 1/4 of at most 36, so
    all their bits lie within 8 bits of the largest product, inside the 14-bit window, and the sum (at most 576) is
    exact in fp32.
  - Codes become E4M3 bytes by a byte permute; each warp turns its scales into fp32 at each stage. The epilogue is the
    TMA kernel's arithmetic, and the quantizer rounds to E2M1 in software (nvfp4_planes.cu's rounding).
  - Error in fp4_dense_tma_test, of sum |w x|: plain 6.6e-8, add 6.7e-8 (the f16 form it replaced: 6.4e-8, 8.4e-8).
    At the 27B's shapes, gate (K 5120) 5.4e-8 and down (K 17408) 1.7e-8, against 3.0e-7 and 8.3e-8 before. Rows are
    bitwise at any chunk length.
  - Speed at 450 W, fp4_dense_tma_test --bench, alternated with the f16 form (ABBA, twice), TFLOP/s new (old):
    gate+up SwiGLU 213-215 (128) at 2048 tokens and 204-205 (127-128) at 4096; down 172-175 (107) and 207 (128); down
    with Add 172-176 (104-105) and 199-200 (124-125). That is 1.60-1.68x.
  - The 12.0 SASS of the file is unchanged. Without a 27B pack, prefill end to end and quality are unmeasured.
  - The sums run in another order than 12.0's block-scaled mma, so a 4090's prompt rows are not a 5090's bits.
- sm_120 code: the SASS of every upstream kernel in the touched files (dense_ops, gdn_window, window_gemm*, fp8_gemm,
  fp4_dense) is identical to upstream 0.4.0's; the 8.9 kernels are trap stubs there.
- `dense_ops_parity` fails only its old baseline, `bf16_rows_dot` + `gdn_gates` at T = 2048 (3.17e-4 against 3e-4, beta
  3.37e-5 against 3e-5): its tf32 mma accumulates below fp32 (the test's own comment), and the engine no longer calls it.
  `bf16_rows_dot` itself passes. The thresholds were left as they are.

## Upstream's own Ada peer and the rest of 0.4.1 (merged 2026-11-18)
- Upstream's `-DPEER_ADA=ON` (#343) compiled a list of peer-tier files for sm_89; here it adds 89 to
  `CMAKE_CUDA_ARCHITECTURES` instead (the start refuses a card whose code the build lacks, `build_archs.hpp`).
  gdn_window.cu keeps the fork's `REC_NO_CLUSTER` stubs; the rest adds no instruction 8.9 lacks. `gqa_attn_parity`
  takes the 4090's own bits below 9.0.
- Output: int8 KV identical; fp16 KV differs from the first token by upstream's design (c8f54503: q and p rounded to
  fp16, one fp16 mma). sm_120 SASS as upstream's but for verify_kernels.cu's two kernels whose constant-bank load reads
  offset 8 instead of 0 (the fork's `g_l2_ahead_sink` comes first in the address table; the same instructions).
- Speed (2 rotated pairs, engine_bench community, int8 KV, 450 W, DDR5-4800): decode_tps 197.4 against 197.9; prefill
  16K +1.8 %, 64K -3.6 % from where the adaptive swaps left the experts.

## Upstream 0.5.0: Hy4-flash, and 0.5.0+58: the shared routing flags (merged 2026-11-20)
- Hy4-flash builds for 8.9 as it is (f16 mma, ldmatrix, cp.async, e4m3 cvt, NVFP4 experts through MMQ; `attend_mma_kernel`
  opts in to 85,760 of 101,376 bytes); parity tests pass, no pack (158.7 GB) run; `file_expert_repin_test` fails on Windows
  (Linux's unpinned RAM copy). Output identical, SASS upstream's, A/B 202.2 / 203.0; +58: #444 replaced the fork's FP4-Local.

## PCIe share of solo decode windows (experiment, 2026-11-20)
- `--exp solo_stage=1` (`stage_frac`, `stage_min`; [keys](docs/configuration/diagnostics.md)) stages CPU misses over PCIe
  in solo windows: no share wins (8 seeds; 0.1-0.35 -2.9..+2.2 %, 0.5 -13.7 %); 0.2-0.5 ms a pass, and the text changes.

## Upstream 0.5.5: Inkling 2 Mini (merged 2026-11-23)
- Inkling 2 (src/models/inkling2) checks no compute capability. On 8.9 its fused window attention (a cluster of eight
  blocks) traps (`INK_NO_CLUSTER`) and `attention_window` takes upstream's split and combine (the same bits); its prompt
  NVFP4 experts take MMQ below 12.x (`fp4_cores()`); its bulk L2 prefetches run a line at a time below 9.0.
- The drafter's `head_final_kernel` read the pick back from the restrict-qualified `*prev` that thread 0 stored; the
  sm_89 compiler hoists that load above the barrier (sm_120's does not). Below 9.0 the pick comes from shared memory.
- CPU 100/100, GPU the 3 known fails; output identical; SASS of 31 files as upstream's; A/B -0.5 % (one slow run).

## Upstream 0.5.6+32: parallel slots, Inkling's CPU experts and MX8 pack (merged 2026-11-23)
- Inkling 2's two new prompt GEMMs (#575) were built for sm_120a alone: every Inkling prompt stopped at "no kernel
  image". The Q8_0 projections take `gemm_ada_kernel` below 9.0 (the TMA kernel's tiles, fragments and int32 block
  dots, loaded by cp.async; `q8_gemm_test` replays it bit for bit). The MX8 pack's MXFP8 experts (layers 20-23) run
  each K=32 block as two f16 mma.sync on the exactly decoded E4M3 codes, the UE8M0 scales on the block's sum (not the
  block-scaled mma's bits; `moe_mxfp8_test` holds). `fp4_cores()` answers per device: the new layer split (#527) may
  pair a Blackwell and an Ada card.
- CPU 104/104; GPU the 3 known fails and the new `ds41_vision_reserve_test` (Windows: WDDM lets an allocation past the
  free VRAM succeed in system memory); Flash-Next output identical (fp16 and int8 KV); sm_120 SASS as upstream's. A/B,
  2 rotated pairs, every run `ram-experts=59.5GB` and the same text: decode_tps 200.4 against 200.3, prefill a tie.
- Below 9.0 a decode window reads no experts into L2 beside the attention (6d7dc337): the guessed experts' prefetch held
  the SMs at the wrong L1/shared split and took the attention's bandwidth. Plain decoding +12 %, MX8 conv / prose +2.9 /
  +4.7 %, same text (both packs alike). Drafts accepted 56 / 97 / 40 % (5090: 68 / 97.5 / 51): deeper drafts pay here.
- Inkling 2 Mini, every expert on the card, 450 W, DDR5-4800. Gate: upstream's `inkling2-bf16-base.kld`, 100 chunks,
  T=1, scored-row base PPL 7.0633. Speed: basalt-bench seed 1, two runs, tok/s; ms/tok: `--spec 1` after the 16K prompt.
  Context: the largest `--max-context` keeping every expert on the card (CLI, card otherwise empty; +/-100 a start).

  | Pack, KV | KLD     | top-1 % | PPL    | conv | struct | prose | 16K   | 64K   | ms/tok | context |
  |----------|--------:|--------:|-------:|-----:|-------:|------:|------:|------:|-------:|--------:|
  | MX8 fp16 | 0.00297 |   97.69 | 7.0727 |  219 |    470 |   184 | 8,597 | 7,444 |   7.17 |  84,572 |
  | MX8 int8 | 0.00346 |   97.51 | 7.0742 |  223 |    476 |   194 | 8,566 | 7,309 |   6.86 | 141,673 |
  | DQ8 fp16 | 0.00298 |   97.70 | 7.0733 |  228 |    450 |   186 | 8,778 | 7,587 |   7.17 |  81,158 |
  | DQ8 int8 | 0.00346 |   97.47 | 7.0746 |  222 |    479 |   186 | 8,739 | 7,442 |   6.87 | 136,085 |

- A 5090 (400 W, MX8): conv 347, struct 628, prose 296, 16K 15,820. int8 reads 288 against 512 MiB of cache a token at
  16K and fits 1.68x the context. DQ8 reads prompts 2 % faster here (upstream: MX8 5 %; likely 8.9's MXFP8 on f16 mma).

## Upstream 0.5.7+39, +79 and +148 (merged 2026-11-24 to 11-26)
- +39: `gpu-mode` / `gpu-share` replace each model's multi-card logic; here every card may be sm_120 or sm_89 in every
  mode (upstream: sm_89 only as a Flash-Next peer). Inkling's tensor-core attention (#626, #606) is f16 mma within the
  opt-in limits; three Blackwell-frozen tests take 8.9 values (ad46f9ef). Inkling's gate (#579's bits) MX8 / DQ8 0.00296 /
  97.73 %; all experts on the card up to MX8 80,918 / 135,718, DQ8 77,500 / 130,129 (fp16 / int8).
- +79: upstream builds one compute capability (#450); here one Blackwell one and 89 ("120;89", "121;89", "89"). #657's
  128x128 Q8 GEMM: `gemm_ada_kernel` gets a 128x128 instance (`q8_gemm_test` bitwise). #652's batched head took the
  hoisted-load fix again (91ea05ad); #673's window ring sums to other bits (an 8.9 hash). Gate MX8 0.00286 / 97.79 %;
  conv -3.3 % and struct -12 % were other texts: over 10 seeds level (conv +1.9 %, se 1.3; prose -0.5 %, se 0.5).
- +148: gdn_window.cu's fork changes on #744's per-form `RecSmem`; `BASALT_MODELS` required (ada_build.bat passes `all`);
  DFlash 2's residual add spelled out below 9.0 (the compiler fused it into an FMA). decode_tps 206.5 against 205.1; MX8
  conv / prose +0.9 / +1.0 %. DFlash 2 on a pack converted here (`--dflash2`): prose +10.8 % (se 1.1), conv +0.8 %,
  struct -1.4 % against DSpark; its drafter costs 1.24 ms a window, 0.55 of it the whole head read as Q8 (the FP4 copy
  needs rows in 128s and the vocabulary is 200,058, on sm_120 too).
- Each: CPU all pass, GPU the known fails (+148 also `batch_graph_memory_test`: Windows lets cudaMalloc run past VRAM);
  Flash-Next output identical; SASS as upstream's.

## Upstream 0.6.0+60: Gemma 4, ERNIE-5.5-Flash, Qwen3.8-35B-A3B, Inkling at 64 requests (merged 2026-11-29)
- Conflicts: gu2.cuh (`launch_dependent_smem` takes the `pdl_kernel_ok` fallback), dense_ops.cu (the gating at 48 or 32
  value heads: the flat form below 9.0 is a template too, `dense_ops_parity` runs both), Inkling's attn / glue / prompt /
  session (#818's `guess_pf` beside `side_reads`; #808 removed moe_finish_kernel). 103 of 106 fork files keep their diff.
- #808 runs Inkling's NVFP4 / MXFP8 experts on tile kernels (experts.cu, sm_120a only, guarded from 9.0): every MX8
  window trapped on 8.9. They now build for 8.9 (E2M1 by a byte_perm table, the same bits), but their f16 MMAs with fp32
  sums take 29 % more GPU time here than the grouped kernels' int8 dot products (q8_1 rows, dp4a): below 9.0
  (`tile_experts`) the session takes native_expert_grouped again, with a finish a block a row (`experts_finish_par`,
  bitwise upstream's finish_rows_kernel, which walks a window in 9 blocks). The grouped stream grids at 2304 x 1152
  (bulk copies) go to the per-tile kernels.
- Gemma 4: a pack with NVFP4 experts is refused below 12.x (its prompts read them with fp4::run); `--experts-mxfp8` for
  every layer runs. Gemma 4 and ERNIE parity tests pass; no Gemma 4, ERNIE or Qwen3.8-35B-A3B pack has been run here.
- CPU 125/125, GPU 178 with the 5 known fails plus upstream's `inkling2_checkpoint_round_trip` (#808 saves fewer
  cells than `running_bytes()` counts) and `adapter_builtin_test` (#820's qwen35moe); SASS of 77 files as upstream's;
  Flash-Next output identical (`--expert-cache 5500`); decode_tps 182.1 against 182.3 (both 12 % below 11-26 at the
  same clocks: the monitor on the 4090, its desktop taking VRAM and GPU time).
- Inkling MX8 after the merge alone: conv +1.3 %, prose -2.5 %, the no-thinking struct text -4.9 %, gate 0.00295 /
  97.60 % (0.00286 / 97.79 % before). Causes: upstream's chain projections (native_q8p_chain_kernel) cost a window of
  2-4 rows 2-6 % more here; the grouped experts' input went through the fast-math native_quantize_q8_1. Below 9.0 the
  planes take the old q8p_w1 / q8p_mma again (`*_ada`; `INK_Q8P_CHAIN=1` the chain) and that input quantize_q8_1_rows
  (IEEE): the gate's rows are the old fork's bit for bit, a window of 2 / 3 / 4 rows +0.1 / +0.6 / +0.9 % against the
  old fork (the integration alone +2.0 / +2.4 / +6.3 %), conv, prose and struct level (one session, interleaved). The
  struct text swings about 2 % run to run on every build (the lookup skip rule's fixed 0.90 rate: 15 or 70 lookups).
- Several requests at once (int8 KV, 4 slots of 2,048, `--vram-reserve-mib 256`: at the default the integration refuses
  four slots though two leave 2.3 GB free): against the chain +0.8 / +2.7 / +2.6 % at 1 / 2 / 4. Windows hold 3 to 5
  rows a request, so the old fork's int8-MMA grouped experts (from 160 entries) ran 20 of 22,396 calls at four: no loss.

## Upstream 0.6.2+312: Qwen3.6-35B-A3B, GLM-5.3-Flash, the 27B's tree verify (merged 2026-12-04)
- Conflicts in 16 files kept the fork's 8.9 handling; #972's `finish_row_kernel` replaces the fork's finish a block a row
  (`experts_finish_par` launches it). NVTX (on where nvtx3 is found) needs `NOMINMAX` on Windows for std::min / max.
- Qwen3.6-35B-A3B: its decode-window experts (moe_tile.cu) were built for sm_120a alone; they build for 8.9 (E2M1 by
  table), and below 12.0 a prompt chunk runs them too, 512 rows at a time, where 12.x takes the FP4 grouped products
  (`fp4_moe_cores`; the chunk scratch still holds their unused ~160 MiB). `qwen35_moe_parity_test` without a pack below
  12.0, random experts: against double 3.6e-4, MMQ 1.2e-2 apart, a token's rows bitwise at half the batch.
- The 27B's UBTree verify (#1195) runs dense windows of up to 32 rows through the cluster `rec_tree32_kernel`; below 9.0
  `rec_split_tree32_kernel` (dynamic shared memory opted in per device) runs them: `dec_gdn_parity`'s 32-row tree within
  7.3e-7 of the CPU. GLM-5.3-Flash checks no compute capability; its tests take 8.9 too, its kernel parity tests pass.
  Given `GLM5NEXT_TINY_PACK` (`tools/convert/glm5next_tiny_pack.py`; their POSIX shell call skips here) the model tests
  pass but `glm5next_pack` (writes to /tmp) and two `glm5next_forward` checks, the same each run (12 tokens in one window
  vs one at a time 2.4e-2 RMS over a 1.9e-2 bound; the Q8_0 twin picks another token), not compared on Blackwell.
- CPU 143/143; GPU 203, 12 skip, the 5 known fails plus `window_gemm_parity` (#1195's vec8 BF16 `norm_pack` sums in
  another order than `rms_norm_rows`, on any card); `dense_kv_k8v5_parity` passed host pointers (fixed). SASS of 53 files
  as upstream's; Flash-Next output identical (fp16 and int8 KV); Inkling's greedy text, gate rows (0.00286 / 97.79 %) and
  batch check as before. A served Inkling pack now makes 64 slots unless `--max-running` caps them: at fp16 KV they do
  not fit beside its experts on 24 GB, so the gate takes `-- --max-running 1`. No 35B-A3B, GLM or 27B pack was run.
- A/B (450 W, DDR5-4800, monitor on the 4090): Flash-Next decode_tps 174.4 vs 172.5 (-1.1 %; struct's same text -0.7 %
  inside a 4 % pair spread, conv another text); the merge keeps 0.2 GiB fewer experts on the card (18.5 vs 18.7 GiB, a
  second cache shrink at start, not traced). Inkling seed 1: conv +1.7, prose -0.9, struct +3.4 % (one old run).

## Upstream 0.7.1: Qwen4-35B-A3B's int8 packs, NInfer's FP8 mix chain, the GDN chunk ring (merged 2026-12-07)
- Conflicts in 23 files kept both sides.  New sources of upstream's that the 8.9 pass builds: `kernels_tile` now holds
  `head_topk.cu` and `q8_mma.cu` (cp.async, bf16/int8 mma, `launch_pdl`: no 9.0 instruction) beside `moe_tile.cu`, all
  three on `BASALT_CUDA_ARCHS_A`; `prefill_i8` and `fp8_tma` likewise (their Ada forms below).
- `prefill::i8` (the int8 dense projections of the published Qwen4-35B-A3B pack): `i8_gemm.cu`'s TMA kernel traps below
  9.0 and `gemm_ada_kernel` runs, the same 32/64/128 x 64/128/256 tiles on cp.async with int8 `mma.sync` and int32 sums
  over the whole K, scaled once: every row's bits are the TMA form's (the format's own contract), one CTA a tile (no
  split K or stream-K).  A pack whose dense projections are int8 only now reads its prompt on 8.9; the int8 *decode*
  paths (`dense_sk`, `dense_tc`'s int8 rows, `native_i8row_mmvq`) needed nothing.
- `kernels::fp8_tma` (NInfer's row-scaled E4M3 W8A8 GEMM): the block-scaled FP8 mma is the Blackwell "a" instruction, so
  `fp8_gemm.cu` has an Ada form of `fp8_a8_gemm_f32/_bf16`: the codes decode exactly to f16 on the way into shared
  memory and the products run on f16 mma with fp32 sums, the token's FP32 and the row's BF16 scales applied once;
  `fp8_a8_swiglu_bf16` / `fp8_a8_shared_down_f32` (no caller in 0.7.1) say so and stop below 9.0.  `common.cuh`'s
  transaction barriers and tensor copies trap below 9.0 and its `mma_fp8_e4m3` below 12.0.
- `hc_fp8` (the pack's E4M3 hyper-connection rows): the mix chain needs the block-scaled mma, so it is off below 12.0
  (`hc_fp8_mix_ok()`); the loader builds an 8-bit copy of each matrix from the landed codes instead
  (`hc8_register` + `hc8_convert_fp8`, a plan `after_reads` step) and the decode reads take `hc_read_ada` /
  `fused_gr_read` on it.  The prompt path still reads the E4M3 rows: `hc_read_f8` and `gr_up_mix_f8` use 8.9's plain
  E4M3 mma (the 14-bit alignment of its sums is the same trade `prefill::fp8` makes, see "The dense stack") and the hc
  down product is `fp8_a8_gemm_f32`'s Ada form.  The copies cost ~1/8 more VRAM than the codes alone and are named in
  `hc8_plan_bytes`.
- `gdn_prompt.cu` (0.7.1's GDN chunk recurrence, NInfer's pipeline): the mbarrier ring exists from 9.0; below it the
  producer and the consumers step through the same slots in lockstep (one `__syncthreads()` a half step, the same
  arithmetic and stripe).  `gdn_gating_proj` keeps its flat form (`dense_ops.cu`).
- `hc_fused.cu` was rewritten upstream (the down items' sums now travel as tagged words with the int8 row scales, in
  place of the `lst` bulk copies); the `HC_SM90_ONLY` guards and `fence_proxy_async` were re-applied to the new helper
  set.  `hc_fused_supported()` still needs a 12.x device, so 8.9 runs `hc_read_ada` / `hc_fused_ada`.
- `gdn_window.cu`: 0.7.1 removed `GIN` (the computed gates) and reworked the segment kernels (`seg_conv_kernel` +
  `rec_split_seg_kernel` from `dec_gdn_gates`).  The fork's `REC_NO_CLUSTER` / `REC_CLUSTER_DIMS` trap stubs,
  `rec_split_tree32_kernel` and the `dec_gdnf_mode()` dispatch were re-applied on top; `kStateOut` is spelled out so the
  split form leaves the commit's state.  Upstream's `DM_REC_NO_CLUSTERS` is replaced by the fork's macro, which is also
  true in the host pass of an 89-only build (there `rec_tree32_kernel` would otherwise be launched and missing).
- `native_mmvq.cu`: 0.7.1's `Q8Planes` gained `row_scales` (the int8-row form).  The Ada planes path (`q8p_w1/q8p_mma`)
  serves the Q8_0 planes; the int8-row form stays on the chain (its scales are one a row) and `q8p_offset_ada` carries
  all three fields.
- `dense_tc.cu`: upstream's `layout_of` now asks `tc_bulk_ok()` before the one-tile and tile layouts, and `wide_ok`
  (the 9.0-only wide int8-row kernels) too; below 9.0 the persistent cp.async kernel takes every layout, and the pair
  kernel/bench are skipped.
- `moe_tile.cu` (Qwen3.6-35B-A3B's decode-window experts): 0.7.1 is the pipelined TMA form, which traps below 9.0;
  `gate_up_tile`/`down_tile` take `expert_tile.cuh`'s per-tile kernels there again (the shapes the fork ran: 8-entry
  tiles of 64 rows over three stages below 128 pairs, 16-entry tiles over six above), after `rows_kernel` builds the f16
  rows.  The tile kernels gained the `x`/`rows` argument (they build those rows themselves now).
- `src/models/deepseek41/kernels/kernels.cmake`: 0.7.1 pins `deepseek41_kernels` to the Blackwell "a" arch; here it
  builds for the whole list again (the fork's `attn_index.cu` has the 8.9 index-key form and `engram.cu` compiles as it
  is), which the `ds41_*` parity tests exercise.  Without it the 89 build had no image for those kernels
  (`CUDA_ERROR_NO_BINARY_FOR_GPU` at the first launch).
- Tests: `i8_gemm_epilogue_test` now also compares the product against the few-token GEMV form (a row's bits at every
  width: T 1 to 5000, 256 and 2048 rows, K 4096 and 512) and `fp8_a8_gemm_test` is new (a double reference on the
  decoded codes, and a token's rows at every width); `hc8_parity` checks `hc8_convert_fp8`'s codes and group scales
  against a host conversion.  All pass on an RTX 4060 Ti (34 SMs), which also found: the new
  `prefill_width_test` passed a *host* weights pointer to the narrow runs (fixed: the device matrix), the segmented-tree
  cases of `gdn_seg_split_parity` compared against a per-segment `dec_gdn_rec` that was not given the segment's
  `tree_parent` (fixed), and `hc_read_ada_parity` and `mid_chain_parity` asked for a 64-CTA grid on a card of 34 SMs,
  more than those kernels' every-CTA-resident rule allows (grids past the SM count are skipped).  `prefill_width_test`
  shows the one-algorithm pinning works on 8.9 too (all four shapes bit-identical at 37 to 700 rows); a launch the check
  accepts but cuBLAS refuses now takes `cublasGemmEx` for that width instead of stopping the engine.  The one test that
  keeps a margin here is `prefill_mmq_mxfp4_test`'s IQ2_XS/IQ2_S gate/up (RMS 1.5e-5 against 1e-5, worst row 3e-4
  against 1e-4): `mmq_host.cu` sets the stream-K split from the planning card's SMs, so a 34-SM card sums in another
  order than the 128-SM one the tolerance was measured on; it is the accumulation order alone (IQ2_XXS, the down
  product, the gathers and the invariance checks all pass).
- Build: `-DCMAKE_CUDA_ARCHITECTURES=89` and `120`, `-DBASALT_MODELS=all -DBUILD_TESTING=ON`, CUDA 13.1, Windows: both
  build clean (MSVC 14.44).  `ctest -L cpu` 147 of 147 (1 skipped); `ctest -L gpu` on an RTX 4060 Ti (8.9, 34 SMs) 208 of
  211, 13 skipped (the pack and two-card tests): the three failures are `ds41_vision_reserve_test` (the WDDM allocation
  past the free VRAM, as at 0.6.2), `dense_ops_parity`'s old baseline (`bf16_rows_dot` + `gdn_gates` at T = 2048, the
  tolerance the fork left as it is) and `prefill_mmq_mxfp4_test`'s IQ2_XS/IQ2_S gate/up margin above.  The server's
  Python tests were not run here (no fastapi/pytest on this machine); the Python sources compile.

## Upstream 0.10.0+761: Mistral 5 Nano, Muse Glimmer 1.5, tensor mode (merged 2026-12-21)
- Merge of upstream `3f481ef20` (761 commits since `5b883398c`) into the fork; 34 conflicted files kept the fork's Ada/Ampere
  paths and upstream's new code, including `gpu_select.cpp` (`arch_supported()` accepts the fork's Ada/Ampere cards in every
  mode), `native_mmvq.cu` (`q8p_ada` over the new `Q8Planes[3]`), `moe_tile.cu` (Ada per-tile fallback beside `e.ff == 256`),
  `gdn_prompt.cu` (Ada lockstep plus upstream `HK`), `mid_chain.cu` (Ada path plus `a3b_tp2`), `fp4_dense.cu` (upstream F32
  SwiGLU / quantize epilogue on `kernel_ada`; the pad rows' token scales zeroed as `quantize_static` does), `moe_mxfp8.cu`
  (upstream W4/dynamic `LiveMT` kernel with f16-mma `mma_mxfp8_ada` / `mma_mxfp8_ada_e2m1` below 10.0), `conversation_store.cpp`,
  `serve/engine/process.py`, `serve/models/__init__.py`, `tools/tokenizer.py`, docs/flags/tests.
- New upstream model **Mistral 5 Nano** (`src/models/mistral5`):
  - `mistral5_kernels` and `mistral5_kernels_parity` build for `${BASALT_CUDA_ARCHS_A}` (89-real beside 120a-real; a
    120-only build is unchanged).
  - `streams.cu`: `step_kernel`'s cluster exists from 9.0; below it (and in a 89-only build) `stream_step` takes
    `step_rows_kernel`, whose sum order is the same.
  - `ops.cu`'s prompt scan (`gdp_scan_prompt_kernel`, bulk copies/mbarriers) runs below 9.0 as `ops_ada.cu`'s
    `gdp_scan_prompt_ada_kernel`: ordinary loads stage one row per `__syncthreads()`, same arithmetic and bitwise hashes.
    (`gdp_scan_prompt_ada` lives in its own file to keep `ops.cu` under the 1000-line limit.)
  - `sdsa.cu`: the indexer's block-scaled `mxf8f6f4` mma is emulated below 12.0 by two f16 `m16n8k16` products from the same
    fragments (`e4m3x2_h2`, exact E4M3->f16), bit-identical between the wide and decode kernels; `sdsa_parity` passes.
  - `q8_1_put.cuh`: below 9.0 its q8_1 block uses native_mmvq's fast-math `.ftz` abs/max/add/div arithmetic so its codes and
    scales match `native_quantize_q8_1` bit for bit (the normal-TU IEEE division differed by one code on the parity data).
  - `bench_mma_peak.cu` traps below 12.0 and `run_mma_peak_bench` prints a skip; only `--bench` reaches it.
  - Prompt projections use `prefill::mxfp8`, whose MXFP8 and E2M1-weight forms already have Ada fallbacks; its `relu2`
    epilogue path handles Mistral 5's W4 experts.
- New upstream model **Muse Glimmer 1.5** (`src/models/museglimmer`):
  - `attn_prompt.cu`: the TMA producer/consumer kernel is guarded below 9.0; `attn_prompt_ada_kernel` runs the same block
    mapping and tile grid synchronously (all threads stage each swizzled fp16 tile of F16/I8/F8/N4 keys and values, then the
    consumer warps run the same qk/soft_pv math). Ring-wrap keys map through `key % cap`; `attn_parity` (F16/I8) and
    `kv_nvfp4_parity` (N4, prompt + decode) pass.
  - `stq_prompt_internal.cuh` + `stq_prompt.cu`: the block-scaled `mxf8f6f4` prompt modes (`Mxfp8All`, `Hybrid`) need compute
    capability 12.0; below it `effective_prompt_mode()` takes the existing FP16->FP32 path (higher activation precision).
    `stq_dense.cu` skips `stq_prompt_mxfp8_prepare_device` below 12.0. Dense and prompt STQ parity tests pass on 8.9.
  - The pack-dependent GPU tests (`museglimmer_forward`, `_draft`, `_batch_draft`, `_kv_state`, `_attn_w4a4`,
    `_vision_pack`) return 77 without a pack; their tests now carry `SKIP_RETURN_CODE 77`.
  - Prompt NVFP4 dense products use the existing `fp4_dense` Ada kernel; decode uses the Ada window_gemm path.
- `window_gemm.cu/.cuh` and `window_gemm_nvfp4.cu`: upstream's TMA-only prompt kernels are guarded below 9.0 and the fork's
  restored `nvfp4_narrow`/`nvfp4_swiglu_narrow` cp.async kernels run there; `tma_device()` picks the path per device.
- Test adaptations for 8.9/8.6: `tests/kernels/mmvq_mx_parity.cu` stores the Ada MXFP8 frozen hashes below 9.0 (Blackwell's
  values stay for 9.0+); `src/prefill/i8_gemm.cu`'s `launch_ada` takes the new `act_scales` argument so sliced outputs read
  the full plane's token scales; `tp_allreduce_parity` builds for `${BASALT_CUDA_ARCHS_A}`; `peer_share_parity` uses
  `peer_dev` for its invalid-share checks on a one-card host.
- Validation on the RTX 4060 Ti (no large model run): `ada_build.bat` BUILD OK (sm_89, all models); CI lint checks pass
  (`platform_boundary`, `stderr_logging`, `check_cu_includes`, `check_file_lines`, `check_model_layering`,
  `check_benchmarks`, `flags/gen --check`, `check_isa_isolation build-ada` 0 AVX-512 functions); CPU ctest 213/213 passed
  (2 pack/device skips); full GPU suite 267 tests: 237 passed (after fixing `i8_gemm_epilogue_test` and `mmvq_mx_parity`
  and rerunning `inkling2_prompt_parity` at 321 s), 26 skipped by pack/two-card/device, 4 pre-existing failures
  (`ds41_vision_reserve_test`, `dense_ops_parity`, `i8p_head_parity`, `moe_fp4_tma_test`); `moe_mxfp8_test`,
  `mistral5_kernels_parity`, `mistral5_sdsa_parity`, `museglimmer_*_parity`, `fp4_dense_tma_test` all pass. Server pytest
  2671 passed / 53 skipped (4 Windows-only files excluded), tools pytest 813 passed / 40 skipped, migrations unittest 18 OK,
  node web-logs test passed. No sm_120 or mixed `120;89` build was rebuilt in this pass; the sm_120 paths are guarded by
  `__CUDA_ARCH__` preprocessor branches only.

## When a new build fails on the card
An illegal-instruction or launch failure means a `__trap()` stub was launched: rerun with `CUDA_LAUNCH_BLOCKING=1`
(and `compute-sanitizer`) to find the kernel, then the runtime predicate that should have excluded it.
