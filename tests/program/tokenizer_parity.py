#!/usr/bin/env python3
"""tokenizer_parity: the C++ tokenizer must give tools/tokenizer.py's ids, exactly, over a corpus.

usage: tokenizer_parity.py <tokenizer_test binary> <tokenizer dir of a pack> [--hf TOKENIZER_JSON] [--big FILE ...]

The golden ids are made here, with the reference tokenizer, from the pack's vocab.json, merges.txt and token_type.json.
With --hf (the checkpoint's own tokenizer.json, read by the `tokenizers` package) the golden ids are Hugging Face's
instead, and the reference must equal them too, encoding and decoding; a case with plain spans
has no Hugging Face counterpart and keeps the reference's ids. Needs the `regex` package (and `tokenizers` for --hf);
without it the test is skipped (exit 77).
"""
import argparse
import json
import os
import pathlib
import random
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))


def load_reference(tdir: pathlib.Path):
    import tokenizer as ST
    names = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json")
    return ST.Tokenizer.from_pack_files({n: (tdir / n).read_bytes() for n in names})


def corpus(tk, big, fuzz_cases=400):
    cases = []

    def add(name, text, special=False, plain=(), cuts=()):
        cases.append((name, text, special, list(plain), list(cuts)))

    base = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb", "def f(x):\n\treturn x  # comment\n",
            "你好，世界", "مرحبا", "\U0001f600\U0001f680\U0001f1fa\U0001f1f8",
            "é́ combining", "\x00\x01\x7f control", " non-breaking space", "1234567890",
            "MixedCASE_and-dashes", "\r\n\r\n", "  ", "x" * 5000, "it's I'M YOU'RE we'VE they'LL he'd 'S 'x",
            "กินข้าว", "हिन्दी कार", "á!́b",
            "!́?", "\n \n  \n   x", "x   \n", "x   ", "   ", "\t\t\t", "\r\r\n\n\r", " 　 x", "\u001c\u001d\u001e\u001f x",
            "​‌‍⁠ zero width", "﻿bom", "퟿￿".replace("￿", "�"),
            "\U0010ffff\U0001fffe", "1²Ⅰ٣ numbers", "a" * 63 + "b", "ab" * 40, "ab" * 100, "abc " * 300,
            "word" * 1500, "你" * 400, "The quick brown fox " * 200, "a\u2581written\u2581metaspace"]
    for i, s in enumerate(base):
        add("base%d" % i, s)
        add("base%d_sp" % i, s, True)
    specials = sorted(tk.special_tokens)
    for lit in specials:
        add("lit_%s" % lit, "x" + lit + "y")
        add("lit_%s_sp" % lit, "x" + lit + "y", True)
        add("lit_%s_plain" % lit, "x" + lit + "y", True, [(1, 1 + len(lit))])
        add("lit_%s_dbl" % lit, lit + lit, True)
        add("lit_%s_edge" % lit, lit[:-1] + lit, True)
    chat = "<|im_start|>user\nHi <think>x</think> <tool_call>{}</tool_call><|im_end|>\n<|im_start|>assistant\n"
    add("chat", chat)
    add("chat_sp", chat, True)
    add("chat_plain1", chat, True, [(0, 14)])
    add("chat_plain2", chat, True, [(0, 14), (24, 31), (40, 60)])
    add("chat_plain_all", chat, True, [(0, len(chat))])
    segmented = "<|im_start|>tool\nline one\n\n  \n<|im_end|>\n<|im_start|>user\nHello world  again<|im_end|>\n"
    add("chat_cuts", segmented, True, [(17, 29), (58, 76)], [26, 29, 58, 64, 71, 76])
    rng = random.Random(1)
    pools = [
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789٣²Ⅰ", " \t\n\r  　\u0085\u001c",
        "'.,;:!?-_/\\()[]{}<>|@#$%^&*+=~`\"", "éñüßőαβджאام",
        "̀́̂ःिัิ‍‌", "你好世界あア가", "\U0001f600\U0001f680❤️✅",
        "  ​﻿­", "힣\U000e0001\U0001d7ce", "<|im_start|>", "<think>", "</think>", "'s", "'re"]
    literals = sorted(tk.special_tokens)
    if literals:                                # literals inside running text
        pools.insert(-4, literals)
    for n in range(fuzz_cases):
        k = rng.choice([3, 8, 20, 60, 200])
        parts = [rng.choice(rng.choice(pools)) if rng.random() < 0.8 else rng.choice(pools[-4:]) for _ in range(k)]
        s = "".join(parts)
        add("fuzz%d" % n, s)
        add("fuzz%d_sp" % n, s, True)
    for p in sorted((ROOT / "src").rglob("*.cpp"))[:40]:
        add("src_" + p.name, p.read_text(encoding="utf-8", errors="replace"), True)
    for p in sorted((ROOT / "serve").rglob("*.py"))[:20]:
        add("py_" + p.name, p.read_text(encoding="utf-8", errors="replace"))
    for f in big:
        add("big_" + pathlib.Path(f).name, pathlib.Path(f).read_text(encoding="utf-8"), True)
    return cases


class HuggingFace:
    """The checkpoint's tokenizer.json as the `tokenizers` package runs it, and how often the reference differs."""

    def __init__(self, path: str, tk):
        from tokenizers import Tokenizer as HF
        self.hf, self.tk = HF.from_file(path), tk
        self.cases = self.encode_bad = self.decode_bad = 0

    def ids(self, name, text, special, plain, cuts=()):
        """Hugging Face's ids for the case (the reference's when it has plain spans or cuts, which Hugging Face does not
        model), the reference checked against them."""
        ref = self.tk.encode(text, parse_special=special, plain=plain, cuts=cuts)
        if plain or cuts:
            return ref
        self.cases += 1
        self.hf.encode_special_tokens = not special
        ids = self.hf.encode(text, add_special_tokens=False).ids
        if ids != ref:
            self.encode_bad += 1
            print("REFERENCE ENCODE MISMATCH %s: %d ids, want %d" % (name, len(ref), len(ids)))
        self.check_decode(name, ids, want_text=text.replace("\u2581", " ") if self.tk.sentencepiece else text)
        return ids

    def check_decode(self, name, ids, want_text=None):
        """The reference decodes as Hugging Face does; a whole case's ids also give back its text, which the C++ test's
        byte round trip checks on its side."""
        got = self.hf.decode(ids, skip_special_tokens=False)
        if got != self.tk.decode(ids) or (want_text is not None and got != want_text):
            self.decode_bad += 1
            print("DECODE MISMATCH %s" % name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exe")
    ap.add_argument("tdir", type=pathlib.Path)
    ap.add_argument("--hf", help="the checkpoint's tokenizer.json: Hugging Face's ids are the golden ones")
    ap.add_argument("--big", nargs="*", default=[])
    a = ap.parse_args()
    try:
        import regex  # noqa: F401
        if a.hf:
            import tokenizers  # noqa: F401
    except ImportError as e:
        print("a package is missing: %s" % e)
        return 77
    tk = load_reference(a.tdir)
    hf = HuggingFace(a.hf, tk) if a.hf else None
    cases = corpus(tk, a.big, fuzz_cases=1000 if hf else 400)
    with tempfile.TemporaryDirectory() as d:
        g = pathlib.Path(d) / "golden.bin"
        with open(g, "wb") as f:
            for name, text, special, plain, cuts in cases:
                ids = hf.ids(name, text, special, plain, cuts) if hf else \
                    tk.encode(text, parse_special=special, plain=plain, cuts=cuts)
                raw = text.encode("utf-8")
                spans = ",".join("%d:%d" % (len(text[:a].encode()), len(text[:b].encode())) for a, b in plain)
                f.write(("CASE %s %d %d %d %d\n" % ("_".join(name.split()), int(special), len(raw), len(ids), len(plain))).encode())
                f.write(raw + b"\n")
                f.write((spans + "\n").encode())
                f.write((",".join(str(len(text[:c].encode())) for c in cuts) + "\n").encode())
                f.write((",".join(map(str, ids)) + "\n").encode())
        r = subprocess.run([a.exe, str(a.tdir), str(g)])
    print("%d cases" % len(cases))
    if hf:
        print("reference against Hugging Face: %d cases, %d encode mismatches, %d decode mismatches"
              % (hf.cases, hf.encode_bad, hf.decode_bad))
        return r.returncode or int(bool(hf.encode_bad or hf.decode_bad))
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
