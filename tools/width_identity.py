"""Does the same prompt read the same when the engine cuts it into chunks of another width (#132)?

    python3 tools/width_identity.py ENGINE --model FILE.basalt [--widths 4096,900,400]
        [--prompts conv,struct,prose,prefill] [--tokens N] [--fixtures DIR] [--out FILE.json]
        [-- COMMON ENGINE ARGS...]

The serve-level width check of any model, the sibling of batch_identity.py (batch) and gpu_identity.py (cards):
CONTRIBUTING's "a token's output must not depend on the batch or window width" over the whole prompt read, which
the product-level gate (tests/cuda/prefill_width_test.cpp) cannot see - a chunk's row count also feeds the
per-chunk expert selection, the resident plans and the window shapes. One engine per width arm (`--serve
--prefill W`) reads the bench fixtures' prompts (the long prefill exceeds a chunk, so multi-chunk reads run) and
greedily generates at temperature 0; every arm's tokens are compared with the first width's.

The per-row head-logits hash (`LH slot position hash` lines via `--exp concur9_logit_hash=1`) is compared for
qwen4exp only: its engine prints LH rows on both the solo and batch-slot paths. Other architectures compare tokens
only and say so in their output (their LH rows are not a gate; a qwen4exp arm with 0 LH rows fails the run, exit 1).

Knobs the plan moves with the width get pinned here: the prompt and conversation caches off (the conversation
cache's root too), the short read off, no drafting, no measured-time decisions (`--reproducible`), and for qwen4exp
packs the adaptive swaps and the prompt CPU expert share (`--prefill-cpu-share 0`; with a share above zero the
per-chunk streaming picks different experts for the CPU, whose rounding differs from the GPU's - a known chunk
channel, documented in docs/precision/qwen4-35b-a3b-prefill.md - so the bitwise gate measures the GPU/dense/GDN/QSA
path alone). Flags restricted to qwen4exp are filtered by arch; everything after `--` is passed as given (a fixed
tier `-- --expert-cache N`). Explicit chunk widths are aligned by the engine to its 16-token GDN / 8-query union
grid (e.g. 900 -> 896), logged as a downgrade and reported as an oddity by this tool.

An arm's effective chunk is read back from its log - an explicit --prefill can still be halved to fit the expert
caches, drop to a smaller step when its prompt buffers don't fit, or step down on the init retry - and printed,
because an arm that silently landed on the reference's width proves nothing. Widths are checked against the
max-context and warned when they do not split the prefill fixture at all. Prints IDENTICAL or DIFFERS per prompt and
the first differing LH row per arm; exit 1 when any arm differs (or a qwen4exp arm has no LH rows), 2 when an
engine fails; `--out` keeps every token and every hash.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from greedy_identity import arch_fixtures, for_arch, model_arch, run, set_args  # noqa: E402
from gpu_identity import logit_rows  # noqa: E402

# the fixtures, the long prefill last: prompts shorter than the narrowest width read in one chunk at the same row
# count in every arm, which proves nothing - the multi-chunk read is what this gate is for
PROMPTS = ("conv", "struct", "prose", "prefill")

# the width arms share everything but the chunk: caches and drafting off, the batched read on, and no
# measured-time decisions: the startup PCIe probe autotunes pcie_frac (the PCIe share of the missed experts
# in the decode windows), and two engines of one config whose probes read 11.3 and 18.3 GB/s (fracs 0.31 and
# 0.50) hashed the multi-chunk prompt differently; --reproducible plans on the driver's link rate, untimed,
# so every start of one config is the same engine
BASE = ["--max-context", "32768", "--prompt-cache", "0", "--prompt-cache-root", "0", "--conversation-cache-mib", "0",
        "--short-read", "0", "--spec", "0", "--reproducible", "--prefill-cpu-share", "0"]
PINNED = ["--adapt-swaps", "0", "--peer-adapt-swaps", "0"]
# every chunk-bearing startup line the fork prints: the auto resolution, a downgrade that fits the caches (startup
# or relend), the own-buffers step down (`a N-token chunk's prompt buffers need ...: M-token chunks`) and the init
# retry (`...: trying a M-token chunk`); the last match in the log is the engine's final width
CHUNK = re.compile(
    r"prompt chunk (?:auto: (\d+)|(\d+) -> (\d+)) tokens"
    r"|a (\d+)-token chunk's prompt buffers need .*?: (\d+)-token chunks"
    r"|trying a (\d+)-token chunk"
    r"|prompt chunk (\d+)\s*$")   # the elastic KV info lines' tail (S4), when no resolution/downgrade line was printed


def effective_chunk(err: Path, asked: int) -> tuple[int, bool]:
    """The chunk the engine settled on (and whether any chunk line was seen): its own words beat the flag it was handed."""
    got = asked
    seen = False
    for line in err.read_text(errors="replace").splitlines():
        m = CHUNK.search(line)
        if m:
            seen = True
            # auto resolution; a -> b downgrade takes b; own-buffers step down takes the trailing new chunk; retry its
            # chunk; the elastic KV tail's prompt chunk N is the engine's settled width too
            got = int(m.group(1) if m.group(1) is not None else
                      m.group(3) if m.group(3) is not None else
                      m.group(5) if m.group(5) is not None else
                      m.group(6) if m.group(6) is not None else m.group(7))
    if not seen:
        print(f"width_identity: no chunk line in the log for width {asked}: chunk 未回读、按所求值计 (counting the asked width)",
              file=sys.stderr)
    return got, seen


def first_diff(rows: list[tuple[str, str]], ref: list[tuple[str, str]]) -> int | None:
    if len(rows) != len(ref):
        return min(len(rows), len(ref))
    return next((k for k, (x, y) in enumerate(zip(ref, rows)) if x != y), None)


def main() -> int:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("--model", required=True)
    ap.add_argument("--widths", default="4096,900,400", help="the --prefill chunk row counts, the first is the reference")
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--fixtures", default=str(HERE.parent / "data" / "bench"))
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    names = a.prompts.split(",")
    arch = model_arch(a.model)
    fixtures = arch_fixtures(Path(a.fixtures), arch)
    prompts = []
    for name in names:
        path = fixtures / f"{name}.ids"
        if not path.is_file():
            print(f"width_identity: {path} is missing", file=sys.stderr)
            return 2
        prompts.append(",".join(path.read_text().split()))   # prefill.ids: its lines are one prompt
    max_context = int(BASE[BASE.index("--max-context") + 1])
    widths = []
    for w in a.widths.split(","):
        try:
            w = int(w)
        except ValueError:
            print(f"width_identity: bad width {w!r}", file=sys.stderr)
            return 2
        if w <= 0 or w > max_context:
            print(f"width_identity: width {w} is outside 1..{max_context} (--max-context)", file=sys.stderr)
            return 2
        widths.append(w)
    if "prefill" in names:
        prefill_tokens = len(prompts[names.index("prefill")].split(","))
        for w in widths:
            if w >= prefill_tokens:
                print(f"width_identity: warning: width {w} does not split the {prefill_tokens}-token prefill into two "
                      f"chunks: this arm has little proving power", file=sys.stderr)
    logits_checked = arch == "qwen4exp"
    base = set_args(["--model", a.model, *for_arch(BASE, arch), "--exp", "concur9_logit_hash=1"],
                    for_arch(PINNED, arch) + extra)
    logs = Path(tempfile.mkdtemp(prefix="width-identity-"))
    print(f"model arch {arch}: " + ("tokens + LH logit rows" if logits_checked else
                                    "tokens only (LH rows are printed by qwen4exp only; logits not compared)"))

    results: dict[int, dict] = {}
    lh_missing = False
    for w in widths:
        r = run(f"w{w}", a.engine, set_args(base, ["--prefill", str(w)]), prompts, a.tokens, logs)
        if r is None:
            tail = (logs / f"w{w}.err").read_text(errors="replace").strip().splitlines()[-5:]
            print(f"width_identity: the width {w} engine failed (logs: {logs})", *tail, sep="\n  ", file=sys.stderr)
            return 2
        chunk, seen = effective_chunk(logs / f"w{w}.err", w)
        rows = logit_rows(logs / f"w{w}.err")
        results[w] = {"asked": w, "chunk": chunk, "tokens": r, "logits": rows}
        print(f"width {w}: chunk {chunk}, {sum(map(len, r))} tokens, {len(rows)} LH rows, "
              f"{len(r)} requests")
        if chunk != w:
            print(f"width {w}: oddity - the engine settled on a {chunk}-token chunk, not {w}")
        if logits_checked and not rows:
            lh_missing = True
            print(f"width {w}: LH rows 0 - the logit gate cannot pass silently (FAIL)")

    ref = results[widths[0]]
    differs = lh_missing
    for w in widths[1:]:
        got = results[w]
        print(f"width {w} vs {widths[0]}:")
        bad_tokens = 0
        for name, r_ids, g_ids in zip(names, ref["tokens"], got["tokens"]):
            if r_ids != g_ids:
                bad_tokens += 1
                i = next((k for k, (x, y) in enumerate(zip(r_ids, g_ids)) if x != y), min(len(r_ids), len(g_ids)))
                print(f"  {name}: tokens DIFFER at token {i}: ref {r_ids[i:i + 5]} got {g_ids[i:i + 5]}")
        if not bad_tokens:
            print(f"  tokens: IDENTICAL ({sum(map(len, got['tokens']))} over {len(names)} prompts)")
        if logits_checked:
            if not got["logits"] or not ref["logits"]:
                print(f"  logits: NOT COMPARED (LH rows 0: ref {len(ref['logits'])}, got {len(got['logits'])}) - FAIL")
                differs = True
            else:
                k = first_diff(got["logits"], ref["logits"])
                if k is None and len(got["logits"]) == len(ref["logits"]):
                    print(f"  logits: {len(ref['logits'])} rows bitwise")
                else:
                    at = k if k is not None else 0
                    r_row = ref["logits"][at] if at < len(ref["logits"]) else ("<none>", "<none>")
                    g_row = got["logits"][at] if at < len(got["logits"]) else ("<none>", "<none>")
                    print(f"  logits: DIFFER at row {at} of {len(ref['logits'])}/{len(got['logits'])}: "
                          f"pos {r_row[0]} ref {r_row[1]} got {g_row[1]}")
                    differs = True
        if bad_tokens:
            differs = True
    if a.out:
        Path(a.out).write_text(json.dumps({"prompts": names, "widths": {str(k): v for k, v in results.items()}}))
    print(f"logs: {logs}")
    print("WIDTH DIFFERS" if differs else "WIDTH IDENTICAL")
    return 1 if differs else 0


if __name__ == "__main__":
    sys.exit(main())
