# GPUs

Three settings say how a run uses its cards. The engine never picks a mode or a cut for you: `gpu-mode` decides, `gpu-share` sets
the proportions, and a mode the model cannot run, or a card that would hold nothing, is refused with the reason before the load.

They mean the same in the server (`"gpu"`, `"gpu-mode"` and `"gpu-share"` in a model entry, or `--gpu`, `--gpu-mode`, `--gpu-share`),
in `basalt` itself and in `basalt-bench`. The server also supports `gpu-mode pool`.

| Setting | Values | Default |
| --- | --- | --- |
| `gpu` | a number (`0`), a list (`0,1`, `1,0,2`) or `all` | GPU 0 alone; one warning at start names the other visible cards (only when `gpu` is unset) |
| `gpu-mode` | `peer`, `split`, `tensor` (Qwen4-35B-A3B and Mistral 5 Nano, two cards), `pool` (server) | none; required when `gpu` names two or more cards, an error with one |
| `gpu-share` | one positive number per card, in the order of `gpu` (`3,1`) | by the mode ([shares](#shares)); an error with one card |

- Cards are numbered as `nvidia-smi` numbers them. The first card listed is the main card; `all` is every visible card in order, so
  GPU 0 is the main card. When `CUDA_VISIBLE_DEVICES` is set, the numbers count within its list.
- On this fork every card, the main card included, may be Blackwell (sm_120), Ada (sm_89) or Ampere (sm_86), in every mode, when
  the build holds its code ([an Ada card](#an-ada-sm_89-card), [an Ampere card](#an-ampere-sm_86-card)); any other card stops the
  start with an error.

- A number past the visible cards or a card listed twice stops the start with an error.
- **Idle cards:** with `gpu` unset and more cards visible, every model warns once at start (`GPU 1 (RTX 5060 Ti) unused; to use
  more cards set gpu (0,1 or all) and gpu-mode`), in the CLI, the server and the bench. It is a warning, not an error. Naming a
  card (`gpu 0`) is a choice and prints nothing.
- **Refused values:** `gpu: auto`, a `gpu` list without a `gpu-mode`, and per-card tuning flags are errors, with the
  valid forms in the message ([upgrading](../changelog/0.5.7.md#upgrading)).

```
gpus: peer; RTX 5090 (nvidia-smi 0) main, share 0.80; RTX 5060 Ti (nvidia-smi 1) peer, share 0.20 (bandwidth)
```

The start prints this line before the load and each card's part after it. The direct engine's `--gpu-plan` checks the model's modes,
prints the choice and shares as one JSON object, and exits. The `basalt serve` subcommand starts the Python server.

### What fits: the plan's memory section

`--gpu-plan` also dry-runs the start's memory on the chosen cards: it opens a context on each card to read its free memory, reads
the pack's header, metadata and small sections (`dense.index`, `experts.layout`, the tokenizer), and lays out what the start
would place there with the same sizes the start uses. No weight is read, so the plan works on a pack that holds only those
ranges. Pass the flags you would start with (`--max-context`, `--kv`, `--gpu`, `--gpu-mode`, `--ple-io`, `--vram-reserve-mib`,
`--expert-cache`); the plan answers for them, and for every `--kv` value gives the largest context that starts and the largest that
keeps all routed experts on the cards with the whole context in use.

To plan the dynamic image reader, add the bare engine switch `--vision`. The server launcher spells it `--vision dynamic`.

```
basalt --model pack.basalt --serve --kv int8 --max-context 262144 --gpu 1 --gpu-plan
```

The memory section of that answer on a 16 GB card, two of its five `largest_context` entries kept (bytes throughout):

```json
"memory": {
  "kv": "int8", "context": 262144, "verdict": "ram", "why": "",
  "experts": {"total": 10240, "bytes": 18119557120},
  "cards": [{
    "device": 0, "visible": 1, "role": "main", "free": 16516710400, "total": 16660430848,
    "reserve": 570425344, "weights": 2732589056,
    "kv": {"bytes": 123153408, "per_token": 12100, "full": 3245534208},
    "workspace": 235979936, "runtime": 494385984, "vision": 0,
    "experts": {"count": 6984, "full": 5219, "bytes": 12359780352, "share": 0.682},
    "used": 15945888736
  }],
  "host": {"experts": 5021, "expert_bytes": 18119557120, "ple_mode": "direct", "ple": 0,
           "pinned": 1264386048, "total": 19383943168, "available": 122246189056},
  "largest_context": {"fp16": {"starts": 537600, "fits": 0}, "int8": {"starts": 977920, "fits": 0}}
}
```

| Field | Meaning |
| --- | --- |
| `kv`, `context` | The `--kv` value and context planned: the flags', or the model's defaults. |
| `verdict` | `fits`: it starts with all routed experts on the cards, and they stay there with the whole context in use. The amounts listed under `host`, including an in-RAM n-gram table, can still take RAM. `ram`: it starts, with routed experts in RAM (at start, or once the context's KV has taken their room). `no`: the start refuses. |
| `why` | For `no`, what is short, in the start's own words. |
| `experts` | The model's routed experts and their bytes (0 for a dense model). |
| `cards[]` | Each card in the start's order: `device` (the start's CUDA number, 0 the main card), `visible` (its place in the plan's `cards` list), `role` (`main`, `peer` for a card that holds experts beside it, `split` for a card that runs later layers). |
| `free`, `total` | The card's memory as read before the start, `free` with `reclaimed`. |
| `reclaimed` | What `--plan-reclaim-mib` counted free on the card on top of the driver's figure (0 without it). |
| `reserve` | What the start keeps free on it: the VRAM reserve, and for a KV pool the spare it leaves beside it. |
| `weights` | Dense weights and the copies the start makes of them: int8 and FP8 forms, the head, the drafter, the decode windows' copies. |
| `kv.bytes`, `kv.per_token`, `kv.full` | The KV and recurrent state the start backs, what one more position adds, and the whole context's. A KV pool backs nothing at start and grows as a conversation does; an elastic KV backs its first cells and takes the rest from the expert cache's last slots. With `--kv-pool full` or a count of tokens (and `--max-running` slots) the start holds the floor up front, so `kv.bytes` is that floor on each card, laid out as the start lays it out: `full` is every slot at the whole context (`kv.full` for one slot), a count is whole conversations of the context and the rest in one. The experts, the verdict and `largest_context` are counted after it, and a floor the card cannot hold is verdict `no` with the start's own refusal and the count of tokens that does fit. |
| `workspace` | The prompt and decode-window buffers held beside the caches. With Muse Glimmer and `--kv-resident host`, each of the two alternating decode buffers on a single GPU holds one window per slot. If they do not fit, one buffer holds one window and excess segments read host memory directly. |
| `runtime` | What the start allocates after it sizes the expert cache: graphs, the CUDA runtime's own memory, the mapping of page-locked RAM, what the first requests add. |
| `vision` | The image encoder on the card. |
| `experts.count`, `experts.full`, `experts.share` | Routed experts on the card at start, once the whole context is in use, and the share of all of them. |
| `used` | The card's memory the start takes: `weights`, `kv.bytes`, `workspace`, `runtime`, `vision` and the experts. |
| `host.experts` | Routed experts no card holds once the whole context is in use: the CPU reads them from RAM. |
| `host.expert_bytes` | RAM that holds experts. The `qwen4exp` page-locked copy is sized up to the whole expert set, and the start refuses a machine whose RAM cannot hold it. |
| `host.ple_mode`, `host.ple` | For a model with an n-gram table: `--ple-io` (`direct` reads rows from the drive, `ram` holds the table in RAM) and the RAM it takes. |
| `host.pinned`, `host.total`, `host.available` | Other page-locked buffers (the token embedding, codebooks, the checkpoint pool), the sum, and the RAM available before the start. |
| `largest_context` | For each `--kv` value the model takes: the largest context (in steps of 1024) that starts, and the largest that is `fits`. 0: none. |

A model whose start sizes its memory as it allocates, without a dry run, answers `"memory": null` with `"memory_reason"` beside it.
The dry run covers:

- Qwen4 and Flash-Next (`qwen4exp`): one card; peer with any number of peers, the experts the main card's cache leaves out and copies
  of its coldest dealt over the peers by their free memory, as the start deals them; split over any number of cards, at the cut the
  start picks, each card's layers, weights, KV and expert cache of its own layers. On one card or in peer mode, the plan
  sizes the main card's expert cache in profile order, using each expert's padded size from `experts.layout`.
  With `--expert-cache N`, the plan stops at N or the end of the ranking, whichever comes first. If those
  experts exceed the estimated room, the verdict is `no`. The plan sizes peer slots in the order the peers load them,
  starting with the ranked experts left off the main card, then any copies from its coldest slots.
  The full-context check counts the packed experts that fit beside the KV cache, even when fewer
  slots of the largest size would fit.
- Qwen3.5/3.6/3.8 (`qwen35`, `qwen35moe`): one card, and split over any number of cards at the start's cut, each card's layers,
  weights and cells.
- Gemma 4: one card. On paged drivers, when the runtime budget is below physical free memory, the dry run stays conservative because it still subtracts the full reserve from the capped reading.
- Muse Glimmer 1.5: one card, and split over any number of cards at the start's cut (the main card filled first), each card's
  layers, weights and cells.
- Mistral 5 Nano: one card, and peer with up to five cards (experts; with two or more peers each holds a share of every layer);
  split is refused. A decode or batch window's pairs for the second cards go from card to card, with no host step, when there are
  at most two second cards and each can reach the main card in both directions; otherwise they go through the host. Prompt chunks
  and the drafter always use the host.
- Inkling 2: one card (the experts that leave for RAM, as the start picks them); peer, those experts dealt to the second card;
  split at the start's cut, each card with every expert of its layers.
- DeepSeek V4.1 Flash, Hy4-flash and ERNIE 5.5 Flash: one card, and peer with any number of peers. The expert tier's placement as
  the start sizes it: the homes each card holds through a prompt at the whole context, the copies beside a short prompt at start,
  the second cards' blocks of layers, and what the RAM tier and the file hold.

The other modes and models answer `null` with the reason, Qwen3.8-27B's peer mode (prompt layers on the second card) among them.
The plan of a split is the start's cut: a card's `kv` is the cells the cut makes room for, which the start backs as conversations
use them.

#### A start that replaces a running server

A server already running on the cards holds memory that its own restart frees. To plan the start that replaces it, pass that
memory per card with `--plan-reclaim-mib`, in MiB and by `--gpu` number; the plan counts it as free everywhere it reads a card's
free memory (the cards' figures, the verdict, `largest_context`, the split's cut), up to the card's total, and reports it per card
as `reclaimed`. The memory a server's processes hold is in `nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory`.

```
basalt --model pack.basalt --serve --kv int8 --gpu 0,1 --gpu-mode peer --plan-reclaim-mib 0:21504,1:3100 --gpu-plan
```

A card the plan does not use is left out; the flag is refused without `--gpu-plan`.

## Modes

- **peer:** the main card runs every layer and decodes; the other cards help. What they do depends on the model: hold and compute
  experts of a mixture of experts, read the last layers of a long prompt, or both.
- **split:** the layers are divided between the cards in order; each card holds its layers' weights and their KV cache and
  recurrent state, and a window or prompt chunk crosses from one card to the next. The cut follows the shares.
- **tensor:** every layer sharded across two cards, each holding half of every weight; both cards compute every token
  ([tensor mode](#tensor-mode)).

| Model | peer | split | tensor |
| --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md#memory) | up to 4 cards: experts and prompt layers | up to 8 cards | refused |
| [DeepSeek-V4.1-Flash](../models/deepseek41.md#cards) | up to 5 cards: experts, a block of layers each | 2 cards | refused |
| [Hy4-flash](../models/hy4-flash.md#cards) | up to 4 cards: experts, a block of layers each | 2 cards: layers up to a cut, the rest with the head | refused |
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md#memory-and-cards) | up to 4 cards: experts and prompt layers | up to 8 cards | 2 cards |
| [Qwen3.8-27B](../models/qwen38-27b.md#cards) | 2 cards: the last layers of long prompts | up to 8 cards | refused |
| [Inkling 2 Mini](../models/inkling2.md#two-cards) | 2 cards: the experts that spill from the main card | 2 cards | refused |
| [ERNIE-5.5-Flash](../models/ernie55.md#cards) | up to 6 cards: experts, a block of layers each | 2 cards | refused |
| [Mistral 5 Nano](../models/mistral5.md#two-cards) | up to 6 cards: experts, a share of every layer each; an sm_86 peer with `-DPEER_AMPERE=ON` | refused | 2 cards |
| [GLM-5.3-Flash](../models/glm-5-3-flash.md#two-cards) | 2 cards: experts, a block of layers sized to the peer's room; an sm_89 peer with `-DPEER_ADA=ON` | refused | refused |

A mode a model refuses is an error that names the modes it runs, for example `gpu-mode split: GLM-5.3-Flash does not run it; it runs
peer`. More cards than a mode takes is refused with the most it takes. One mode per run.

## Request pooling

With `basalt serve --gpu 0,1 --gpu-mode pool`, the server runs one single-GPU engine per selected card. In a config file
set `"gpu": "0,1", "gpu-mode": "pool"` in the model entry. `gpu: all` uses every visible card. Each card needs room for
its own model and KV cache. The slot limit `max-running` applies per replica; a list gives each card its own, in the
order of `gpu` (`"max-running": "16,8"` runs 16 slots on the first card and 8 on the second), for cards of different
sizes. Pool mode has no `gpu-share` setting. A cold pool load may start its replicas at once (Linux, when memory
headroom covers a private copy per replica); otherwise replicas load one after another, as before.
For mistral5 and DeepSeek-V4.1-Flash, replicas whose RAM expert tier is complete (and copies-only) may
share one host-RAM backing region for the expert payload across the pool instead of one private copy per
replica (each replica still registers its own mapping of the region), so host RAM grows by one payload
plus small per-replica tracking rather than one payload per replica. A per-expert layout shares the same
way: each layer starts on a 2 MiB boundary and its experts sit at their exact sizes. A replica that is
not eligible to share, or is refused admission, keeps a private tier, as before.

Clients use the same model alias for every request. The server sends each request to the least full replica (its
outstanding requests over its slots; with equal slots, the one with the fewest) when it has no affinity, and among
replicas with room it prefers one that is reading no prompt: an engine reads one prompt at a time, so a request sent to a
reading replica waits for that read even with free slots. A session ID keeps the conversation on the last replica that served it.
Without a session ID, the default is to prefer the replica with the longest recently seen prompt prefix, unless that
replica is reading a prompt and another with room is not. Both preferences use a
less busy replica when the preferred replica is full and the other has room. Replicas tied on both load and slot count take turns receiving new session IDs.
When every replica is full, a request waits in the server's queue without a replica and takes the first slot that frees:
on its preferred replica when that one has room, else on the replica that freed it.

With `--pool-spread` (config `"pool-spread": true` in `server`), requests without a session ID go to a replica with
room, one reading no prompt first, then the one with the fewest outstanding requests. If those are equal, the longest
shared prefix still wins. Session routing
uses the same policy with or without this option. Spreading can require reading a prompt again on a colder replica.

Each response is generated on one GPU. `/metrics` reports the aggregate generation rate and each replica's GPU and
state. When the router switches to another configured model, it waits for requests on every replica to finish.

## Shares

Give one positive decimal weight per card. The engine reduces the ratio to whole numbers before normalizing the shares
to sum to 1. Equivalent inputs such as `91,37` and `9.1,3.7` therefore give the same layer cut even at a rounding boundary.
Shares stay fixed for the run. What a share divides depends on the mode.

| Mode, part | What the share divides | Default without `gpu-share` |
| --- | --- | --- |
| split | each card's bytes: its layers' weights plus their KV and state at the context and slots, and what the card holds whatever its layers; the cut is the layer nearest the shares. Without `gpu-share`, a part that does not fit moves layers onto a card with room. With `gpu-share`, a part that does not fit is refused | free VRAM at start |
| peer, experts | the experts the main card does not hold, dealt hottest first to the peers; the main card fills first. Flash-Next and Qwen4-35B-A3B then deal copies of the main card's coldest experts until the peers' room is gone | the peers' measured host links when the model measured every peer, otherwise their free VRAM |
| peer, prompt layers | the layers of a long prompt's chunk: the main card reads the first part, each card the next by share | memory bandwidth |
| peer, the main card's hot share | only with `gpu-share`: Flash-Next interleaves the hottest experts between the main card and a peer by share | off: the main card keeps the hottest |

A part that still does not fit its card is refused with the numbers (what it needs, what is free); lower that card's `gpu-share`,
`max-context` or `max-running`. A split cut that already fits is left as the share of every byte. Without `gpu-share`, one that does
not fit moves layers onto a card with room before the refusal. A peer that would hold nothing (the main card holds every expert,
or its room is gone) is refused too, with `use gpu 0`. Flash-Next and Qwen4-35B-A3B refuse a peer only when its room is gone: beside a
main card that holds every expert a peer holds copies only.

## Peer mode

- **Experts (Flash-Next, DeepSeek, Hy4-flash, Inkling, ERNIE-5.5, GLM-5.3-Flash).** Each peer holds experts the main card does not and computes their rows in
  every decode window, following the conversation like the main card's cache. The rows are the main card's kernels' rows, so where an
  expert sits does not change them. Flash-Next and Inkling deal the experts one by one, hottest first; DeepSeek, Hy4-flash, ERNIE-5.5 and
  GLM-5.3-Flash give each peer a contiguous block of layers, sized to its room - for one GLM peer that is the whole model, holding as
  many experts of every layer as its VRAM pays for (`expert homes of 288 per layer: main card 0, second card 49, RAM 239`).
- **Prompt rows.** A peer also computes its experts' share of each prompt chunk: Flash-Next balances each routed-only layer
  (below `kStreamAllMinPeer`) between the peer and main card from hardware throughput rates and host links (driver-only under `--reproducible`).
  A model whose session reads no prompt stages has no share to take, and its peer computes expert rows only - GLM-5.3-Flash is that
  model, and it asks for no prompt-staging buffers at all. Inkling prices each layer's take with the shared `peer_take` price. At
  load, an estimated row distribution decides which layers the peer prefill arena holds host copies of (filled at load); at prompt
  time, the take of a chunk is computed from that chunk's real routed rows, and the second card computes that share of the layer's
  rows; the main card runs the rest (from the spill arena where the layer is held, from its own copies otherwise). The arena is
  taken for a layer only when the second card's host link is the slower of the two and the arena's future is clearly faster; a layer
  that declines crosses to the second card as it does without it. The second card's prompt lane and its page-locked row buffers are
  opened once, on the first layer of a read that needs a non-zero share, and stay open for every read after them, until the prompt
  path is torn down; a read whose shares are all zero never opens them. If the lane cannot be opened for a layer the arena does not
  cover, the whole prompt read fails (a `basalt::log::warn` line with the reason is the operator's clue) - a large prompt can fail
  on a card that is out of room rather than run slower.
- **Prompt layers (Flash-Next, Qwen3.8-27B).** A long fresh part of a prompt is read as a pipeline over the cards while no other
  conversation decodes: the main card reads the first layers of a chunk and hands it on, a peer reads the next layers while the cards
  before it read the next chunks, and the main card reads the last chunk whole. Decode never uses the stage.
  - Flash-Next's cuts come from the shares over layers 2 to the last. With two cards and no `gpu-share`, the share's cut is the most
    layers the stage reads: after each long read the cut moves toward the main card when the stage was the pipeline's long pole
    (a `prompt split:` line says so), so a card slower than its memory bandwidth suggests does not hold the read back. A given
    `gpu-share` is kept exactly. A part shorter than a chunk, a chunk under 4,096 tokens, a
    chunk short enough to be read routed-only on a slower peer, and a prompt that arrives while other slots decode stay on the main
    card.
  - A peer's weights, prompt state and buffers go into its tier's last slots for the read, so outside a prompt decode does not change.
- **Per-operation splits (Flash-Next).** A peer whose memory is faster than the main card's takes a share of each GDN mixer and of the
  head ([the GDN split](../precision/qwen38-flash-next.md#gdn-split-across-two-cards)). The head share prices its two crossings
  at the peer card measured host link rate and the solo window width, so a peer on a narrow link takes no head share.
- **Copies of the main card's experts (Flash-Next, Qwen4-35B-A3B).** A peer fills the room left after the experts the main card
  does not hold (all of it, beside a main card that holds every expert) with copies of the main card's experts, coldest first. The
  elastic KV takes the main card's coldest slots as a context grows, in steps of any size; an expert with a copy stays on a GPU,
  where without one it would be read from RAM, and its rows are computed on the peer in the next window. A copy serves no route
  while the main card holds its expert, so an idle peer costs a window nothing, and it is the first to give its slot to an expert
  the adaptive rounds or the KV move to the peer. When the KV gives its cells back, the main card takes experts a peer holds into
  its slots again, at a lower weight than ones nothing holds. The start line says how many there are (`peer GPU 1: N experts, ...
  M of them copies`). Copies come from the RAM copy, so there are none with `peer-exclusive`. A peer shared with another service
  needs a larger `peer-reserve-mib`, since the start fills the card to it.
- **Tuning:** `peer-reserve-mib` (default 600) is the VRAM each peer keeps free beside its experts and prompt buffers: one value
  for every peer, or a comma-separated list (a JSON array in a config file) with one value per peer in `gpu` order. `peer-exclusive`
  keeps the peer's experts out of RAM when RAM is short. For Qwen4-35B-A3B, `no-prompt-split` reads long prompts entirely on the
  main card while the peer still computes its experts' rows. This helps when the peer takes longer to read its share of the layers.
  `gpu 0` keeps everything on the main card.

What a peer does and does not change:

- **Qwen3.8-27B:** a long prefill reads faster than on one card; decode stays on the main card.
- **Inkling 2 Mini:** a peer helps only when experts spill beyond what the main card's elastic copies cover. At default settings one
  card is fastest, and a peer is refused when the main card holds every expert
  ([Inkling](../models/inkling2.md#two-cards)).
- **GLM-5.3-Flash:** over the perplexity gate's real text a GeForce RTX 4070 Ti SUPER peer took 51.6% of the main tier's expert lookups
  and ran the gate 28% faster (422.4 against 586.5 s), with perplexity inside the tier's own run-to-run band - 5.5328 against 5.5217,
  where two one-card runs of the same rows agree on 92.55% of the picks. Nothing pinned, which is what a user runs,
  `basalt-bench` over two 1,200-token fixtures in alternating arms reads 15.2 against **20.1** tok/s over `conv` and
  16.8 against **23.2** over `prose` (+32% and +38%), the peer taking 48% of the lookups off the host's path. With the
  tier frozen, so the peer computes only the experts it holds, a decode run is 12.5% faster - the frozen arm
  understates the peer by 3x ([GLM-5.3-Flash](../models/glm-5-3-flash.md#two-cards)).
- **Rounding:** a peer's prompt reads differ from one card's at summation-order rounding, the
  same as any reordering of the experts' sum. `--diag-main-card-bits` makes Flash-Next's other cards compute the main card's bits,
  and the prompt stages are then bitwise ([diagnostics](diagnostics.md)).

## Split mode

Each card runs a block of layers, one after another, with the window handed to the next card once. The cut is made at start by the
shares, before any weight is placed; every card holds only the dense weights of its own layers, and its leftover VRAM goes to that
model's experts or caches.

- **Flash-Next:** the experts no card holds are read from one pinned RAM copy that all stages share, and each card's adaptive swaps stay
  within its own layers.
- **Flash-Next and Qwen4-35B-A3B:** with a layer split on two cards and two or more chats decoding, the engine runs two chains of windows. One
  chat's window can run beside the other chain's. A single chat runs as before. The pipeline is on by rule, with no flag. It
  starts only when every expert of both cards fits in VRAM with its reserve. If they do not fit, the start log says
  `pipe batch: off: experts would leave VRAM`, and the split runs as before. A new chat's prompt read drains the pipeline first.
  With `--vision cpu`, text batches can use the pipeline. It pauses while any slot holds pictures.
  With the in-engine image encoder or in reproducible mode the second chain is not built.
  The batch line reports it: `pipelined N (chain A a, chain B b)` counts the windows run
  through the pipeline, and `drains D (K for upkeep)` counts the drains, K of them from upkeep, which runs every 256 jobs.
  Measured on Qwen4-35B-A3B only, on two 16 GB cards: the batch identity check gave identical tokens at 2 and 4 slots. When the KV needs room for an expert slot, the second chain gives its VRAM back, and the pipeline stays off until a restart (the log line `pipe batch: off: chain B gave its VRAM to the KV` reports it).
- **Hy4-flash:** two cards divide the layers (dense weights, KV caches, and one expert tier per card) over one shared CPU expert pool,
  including with several slots. On two equal-sized, equal-speed smaller cards (such as two 16 GB Blackwell cards), splitting raises
  per-layer expert VRAM residency and can beat `peer` on decode; on strongly asymmetric pairs (such as a 32 GB main card with a 16 GB
  second card) or where one card already holds most experts, `peer` (or one card) stays faster because the slower card paces the
  split ([Hy4-flash](../models/hy4-flash.md#cards)).
- **Qwen3.8-27B:** the output is the main card's alone to the bit ([27B](../models/qwen38-27b.md#cards)).
- **Inkling 2 Mini:** a split holds every expert of its layers on its card; it is slower than one card at the contexts where
  one card holds or copies back its experts ([Inkling](../models/inkling2.md#two-cards)).
- A split costs a fixed part of a window per crossing: use it for a model or context that does not fit one card (or for Hy4-flash on
  two symmetric 16 GB cards), and a peer where one card is much larger or faster.

## Tensor mode

Qwen4-35B-A3B with `--gpu 0,1 --gpu-mode tensor` splits every layer between two cards: half the attention heads, half of every
expert's rows on each, summed across the cards after each half layer. Every expert stays in VRAM, so two
16 GB cards hold the whole NVFP4 pack, and a decode window reads half the bytes on each card.

- **Needs:** two sm_120 cards, `basalt serve` or `basalt-bench` (a one-shot `basalt` run is refused), and a pack with
  `dense_i8` and `hc_fp8` rows (the published NVFP4 pack).
- **Two different cards:** both hold the same halves, so the card with less free VRAM bounds what fits, and every step
  waits for the slower card at each sum. The start line names both cards and, for two different ones, the card with less
  memory bandwidth: `gpu-mode tensor: GPU 0 (RTX 5090) and GPU 1 (RTX 5060 Ti) link over host memory, paced by GPU 1
  (RTX 5060 Ti)`. Either card may be listed first; the first card plans the window products' splits for both.
- **Link:** with CUDA peer access both ways (`nvidia-smi topo -p2p r` shows `OK`) each card writes its sums straight into
  the other's memory; without it (most consumer boards) they go through pinned host memory. The start line says which
  (`link over P2P` or `link over host memory`). `--diag-tensor-link host|p2p` picks one. In every mode the start copies test
  data over each pair's direct link first; a pair that returns wrong data is named in a warning and uses host memory.
- **Room:** both cards must hold their half of every expert. With several slots the start estimates both cards before
  it reads the weights, takes the largest count estimated to fit and says which card was short. Reserving the memory can
  lower that count again. One slot is tried as it is: when its experts do not fit, the start is refused. Lower
  `vram-reserve-mib` or `max-context` then. The prompt buffers are sized after the load from the memory left, so a start whose halves all fit can still
  stop there; a shorter `max-context` leaves them more room.
- **Drafting:** DFlash 2 and `--drafter mtp` draft on the first card, whole, from the first card's rows; greedy output is the
  same with drafting on or off. `--drafter dmtp` is refused.
- **Prompts:** each card reads every prompt token through its half of the weights. After each half layer each card packs
  its partial's rows (12-bit codes, a BF16 scale per 32 values), sends them to the other and sums both, in row slices that
  overlap the next work: 25/16 bytes an element each way. The copy engines move them on either link, so the link
  does not hold the cards' SMs.
- **A failed sum:** a sum that waits more than 1 s for the other card fails its window or prompt read (its requests
  get an error), and the link is reset before the next one. The engine ends only when a card does not finish its work
  within 5 s of the failure or reports a CUDA error.
- **Rounding:** each card's half of a product stays FP32 until the sum, which adds card 0's partial first and rounds to
  BF16 once, as one card rounds the whole product. The output is not bitwise one card's: the partials split each
  product's sum in a different order ([precision](../precision/qwen4-35b-a3b-tensor.md)).

Mistral 5 Nano with `--gpu 0,1 --gpu-mode tensor` splits every layer the same way (half the heads and rows on each card,
the head in 128-row stripes), but each routed expert lives whole on one card or the other, with every expert in pinned RAM
and the CPU computing the ones neither card holds ([Mistral 5](../models/mistral5.md#two-cards)).

- **Needs:** two sm_120 cards, one slot (`max-running 1`), no `vision`, no `kv-pool`; with the drafter, the subset draft
  vocabulary.
- **Link:** as above: P2P with peer access both ways, else pinned host memory; `--diag-tensor-link host|p2p` picks one.
- **Room:** each card holds its half of the dense weights, its KV cells and window buffers; the experts fill what is left
  above `vram-reserve-mib` on each card. `--gpu-plan` prints each card's part ([precision](../precision/mistral5.md#tensor-mode)).

## Two 16 GB cards

`gpu "0,1"` with `gpu-mode "peer"` on two cards of 16 GB (two RTX 5080s, say) has each card hold experts in what its VRAM has left. The
engine sizes the second card to leave room for its prompt buffers (about 200 MiB, computed) and `peer-reserve-mib` more (default
600 MiB, at least 128). If the start prints `prefill peer: the peer's buffers do not fit`, raise `peer-reserve-mib` (a display or
another program may be using the card) and its experts shrink by the same amount. `peer GPU 1: N experts` says how many it holds, and on
Flash-Next and Qwen4-35B-A3B how many of them are copies of the main card's experts.
For Hy4-flash on two equal 16 GB Blackwell cards, `gpu-mode "split"` is an alternative that splits both the layers' dense/KV footprint
and the expert tiers across both cards.

## An Ada (sm_89) card

On this fork every path also runs on sm_89 (Ada): an Ada card can be the only card, the main card or any later card, in
every mode a model runs. The build must hold its code: `-DCMAKE_CUDA_ARCHITECTURES=89` for Ada cards alone, `"120;89"`
beside a Blackwell card (`-DPEER_ADA=ON` adds 89 to the list). The engine refuses at start a card its build holds no code
for. On 8.9 the kernels that need thread-block clusters, bulk async copies or FP4 tensor cores are compiled out and their
callers take plain kernels ([Ada port notes](../../ADA_PORT_NOTES.md)). Upstream's `-DPEER_ADA=ON` builds only
Flash-Next's peer kernels for sm_89 and refuses an Ada main card, `split` and the other models' peers; here none of that
is refused. On a Blackwell + Ada pair:

- Flash-Next, `split`: both cards read NVFP4 prompts through MMQ (its FP4 prompt kernels run only when every card that
  reads prompt layers is 12.x), so the buffers, chunk plan and row rounding are the same on both. Its decode does not
  use FP4 tensor cores.
- Flash-Next, `peer` with a Blackwell main card: the older tier card reads no prompt layers (the start prints `prompt
  split: off (a tier card has no FP4 tensor cores, so the main card reads every layer)`), the main card keeps its FP4
  prompt kernels, and the tier card computes its experts' rows of a chunk through MMQ.
- DeepSeek and Hy4-flash take an Ada main card or peer: their kernels build for 8.9 as they are (DeepSeek's parity
  tests pass here). No pack of either has been run here.
- Inkling 2 Mini runs on an Ada card alone (both packs run here). In `split` or `peer` each card picks its own prompt
  kernels (FP4 experts only on 12.x, the Q8_0 projections and MXFP8 experts in their 8.9 forms).
- Gemma 4 and ERNIE-5.5-Flash build for 8.9 and their parity tests pass here. A Gemma 4 pack with NVFP4 experts is
  refused below 12.x (its prompts read them on FP4 tensor cores): convert it with `--experts-mxfp8` for every layer.
- Qwen3.6-35B-A3B: below 12.x a prompt chunk's experts run the decode window's tensor-core kernels, 512 rows at a time,
  instead of the FP4 grouped products (`qwen35_moe_parity_test` checks them here on random experts).
- GLM-5.3-Flash builds for 8.9 and its kernel parity tests pass here; an Ada card may be its main card or its peer.
- Qwen4-35B-A3B reads its prompt on 8.9 too: the published pack's int8 dense projections run `prefill::i8`'s Ada
  GEMM (the same exact int32 sums, so the rows are the 12.x form's bits) and a pack whose hyper-connections are FP8 rows
  (`hc_fp8`) is read through an 8-bit copy the loader builds from them; the FP8 mix chain itself needs 12.x
  ([Ada port notes](../../ADA_PORT_NOTES.md)).
- No pack of Gemma 4, ERNIE, Qwen3.6-35B-A3B or GLM-5.3-Flash has been run here.
- Not run here: no second card was available, so every two-card mode has been checked only by the parity tests and
  with the 4090 alone running the `"120;89"` binary.

## An Ampere (sm_86) card

An Ampere card (RTX 30 series, RTX A2000 to A6000) follows the Ada card's rule: the only card, the main card or any later
card, in every mode a model runs, in a build that holds sm_86 code (`-DPEER_AMPERE=ON` adds 86 to
`CMAKE_CUDA_ARCHITECTURES`; this fork's release archives are built for `"120;89;86"`). sm_80 cards (A100) are refused: the
build holds no code for them. An 8.6 pass takes the 8.9 kernels, with three differences, because Ampere has neither the
E4M3 conversion nor E4M3 tensor cores:

- E4M3 codes become f16 or bf16 in software (`narrow_bf16.cuh`: the bits moved into an f32 and the exponent rebiased by
  one multiply), exact, checked on every input by `narrow_bf16_parity`.
- The dense FP4 prompt product (`fp4_dense`'s `kernel_ada`) sums each 16-value scale group on the INT8 tensor cores: the
  operands hold twice each E2M1 code, so the s32 sum is four times the group's and exact, and a quarter of it is the number
  8.9's E4M3 tensor cores give. Every later operation is the same, so an Ampere card's prompt rows are an Ada card's bits.
- The FP8 prompt product (`fp8_gemm`) decodes its codes in software before the same f16 product.

Both older generations lack thread-block clusters (they start at compute capability 9.0), so the 8-bit hyper-connection
read runs there as three kernels (`hc8_gr_unclustered.cu`: norm, down, up, a tile of 8 tokens at a time) in place of
0.6.2's cluster pair; `hc8_gr_read_multi` picks by the card. The persistent 8.9 kernels (`hc_read_ada`,
`hc_fused_ada`, `mid_chain_ada`) are built at Flash-Next's widths: a model of another width (Qwen4-35B-A3B, 2,048)
takes the general kernels on an older card.

Measured on one RTX 3090 on Windows (24 GB, a PCIe 4.0 x2 slot, the `"120;89;86"` binary, CUDA 13.0):

- GPU tests on the card alone: every test passes except the five that fail on an RTX 4090 too (`file_expert_repin_test`,
  `gdn_head_split_parity`, `dense_ops_parity`'s old baseline, `ds41_vision_reserve_test`, and `prefill_mmq_mxfp4_test`'s
  IQ2_XS / IQ2_S rows at the same 2.96e-4) and `prefill_hc_up_mix_test` at 129 tokens, where cuBLAS, the test's
  reference, sums in another order on this card (the kernel is bitwise at every other width, position independent, and
  2.6e-7 from the double reference). The persistent 8.9 kernels (`dm_route_ada_parity`, `hc_read_ada_parity`,
  `hc_fused_ada_parity`, `mid_chain_parity`, `q8_gemm_test`) pass bitwise on 8.6.
- Qwen3.8-27B (NVFP4 pack, 32,768 context, INT8 KV): 16.0 GiB on the card and 2.4 GiB of RAM, loaded in 5.7 s, card peak
  20.2 GiB. Decode with the block drafter 69 to 95 tok/s on chat prompts and 173 to 182 on JSON, 31 without it; a cold
  14,000 or 28,000-token prompt reads at 1,040 to 1,090 tok/s. Sleep (`--idle-sleep`, `POST /v1/sleep`) frees the card in
  7.0 s and wakes in 6.8 s over that x2 slot, and the next reply is correct.
- Inkling 2 Mini (NVFP4-DQ8 pack, 32,768 context, fp16 KV): 16.2 GiB on the card and 0.9 GiB of RAM. Decode 150 to 168
  tok/s on chat prompts and 212 to 215 on JSON; cold prompts read at 3,940 to 4,000 tok/s.
- Flash-Next (NVFP4-DQ6_K pack, 32,768 context, fp16 KV) on the RTX 3090 alone: 20.7 GiB on the card, 47.7 GiB of RAM.
  Decode 33 to 53 tok/s; cold prompts read at 750 (14,000 tokens) and 1,290 tok/s (28,000).
- The same binary on an RTX 5090 (the Blackwell half, which the Ada port had not run): Qwen3.8-27B decodes at 200 to
  281 tok/s on chat prompts and 514 to 538 on JSON and reads cold prompts at 13,700 to 14,900 tok/s, and Flash-Next
  alone reads them at 5,640 and 8,050 tok/s: the figures of the 0.5.5 build on that card. Of its GPU tests, four of
  the 4090's known ones fail (`file_expert_repin_test`, `gdn_head_split_parity`, `ds41_vision_reserve_test`,
  `prefill_mmq_mxfp4_test`), and so do `ds41_router_parity`, `ds41_attn_index_parity`, `ds41_dspark_parity` and
  `gqa_attn_parity`: their frozen hashes for 9.0 and up were taken on Linux, and on Windows the router's hash on the
  5090 is the value the tests hold for a 4090 (the inputs come from the standard library's distributions).
- Open: `dec_moe_parity --nvfp4` stops at its TMA kind on the 5090 with this binary (`dec_moe_vram: formats 40 / 40`:
  the TMA expert kernel reports no blocks) and passes in a 120-only build of the same source. The engine never selects
  that kernel (`vram` is -1 in `expert_resources.cpp`); the cause has not been found.
- RTX 5090 main card with the RTX 3090 as Flash-Next's tier (`gpu 0,1`, `gpu-mode peer`): 8,569 experts on the 3090,
  decode 114 to 168 tok/s, cold prompts 4,415 and 6,496 tok/s (the 0.5.6 build of this fork: 5,190 and 7,930).
- Two RTX 3090s (a second machine: Ryzen 9 5900X, 16 GB of RAM, the cards on x8 and x4 links, Windows 11), Qwen3.8-27B,
  INT8 KV. One card at 32,768: decode 73 to 102 tok/s on chat prompts and 187 to 192 on JSON, cold prompts 1,170 to
  1,190 tok/s. `gpu 0,1` with `gpu-mode split` at 131,072: 8.4 and 7.6 GiB of weights, 12.4 and 12.5 GiB used, decode
  77 to 106 and 195 to 199 tok/s, cold prompts 1,620 (14,000 tokens) and 1,800 tok/s (28,000). At 262,144 the split
  takes 14.2 and 15.0 GiB and answers. `gpu-mode peer` does not start there (`out of page-locked memory for the token
  embedding`): its page-locked buffers and the 2.4 GiB embedding do not fit 16 GB of RAM. Sleep is refused for the same
  reason (`the model stays awake (RAM: 4411 MiB free, 31088 MiB of GPU state to hold and 8192 MiB to keep)`).
- Not run: an Ampere main card with a Blackwell tier, `split` over unlike cards, `peer` on two older cards with enough
  RAM, the Hy4-flash and DeepSeek packs on 8.6 (their kernel tests pass), a pack with F8_E4M3 projections, and Linux.

0.6.2 of this fork, one RTX 3090 on Linux (the `"120;89;86"` binary, CUDA 13.5, 8,192 context, each model alone on the
card, 2026-12-04):

- Qwen4-35B-A3B (NVFP4 pack): 18.9 GiB on the card and 0.5 GiB of RAM, loaded in 4.6 s, every expert resident. Decode
  238 tok/s with the drafter on a chat prompt (84% of drafts accepted); a 2,255-token prompt and its 141-token answer
  took 1.6 s, the follow-up turn read 23 new tokens beside 2,395 cached ones, two requests ran at once, a tool
  call came back well formed, and with `--vision dynamic` it named the shapes and colours of an image.
- Qwen3.8-27B (NVFP4 pack): decode 88 to 148 tok/s, a 2,285-token prompt and a 195-token answer in 4.3 s;
  `POST /v1/sleep` took the card from 20.6 to 1.8 GiB and the next request woke it in 3.7 s with a correct reply.
- Flash-Next (a Q4_K_M pack): 21.3 GiB on the card and 57.8 GiB of RAM, decode 51 tok/s, two requests at once, a tool
  call. Hy4-flash (NVFP4): 7.2 GiB on the card and 78.2 GiB of RAM, decode 30 tok/s.
- Ergo's test pack: every layer's dump is the bits of the 0.5.7 build on the same card.
- GPU tests on the card: 164 of 202 pass. Six that passed with 0.5.7 fail and are open: `dec_gdn_parity`
  (its new split case is refused: `dec_gdn_rec_split: invalid arguments`), `qsa_seg_parity` (a window of two
  sequences differs from one sequence in a few scores), `window_gemm_parity` (`norm_pack` against the two-step form),
  `native_grouped_parity_glue`, `gdn_head_split_parity` and `dense_ops_parity`'s old baseline at 32 value heads. The
  models above answered correctly all the same; a card of 8.9 was not run.
- Not run on an older card: Inkling 2 Mini with 0.6.2 (`inkling2_experts_parity` stops in a kernel launch on 8.6),
  DeepSeek, and the models new since 0.5.7 (Qwen3.6-35B-A3B, ERNIE-5.5-Flash, Gemma 4, GLM-5.3-Flash: GLM's kernel
  tests ask for 12.0 or 8.9). In-engine sleep of a mixture-of-experts model needs the driver's process checkpoint.


Three or more cards are community-tested: the path is checked on two cards. Reports from machines with three to six cards
are welcome ([community](../community.md)).
