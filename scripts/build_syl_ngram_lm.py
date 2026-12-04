"""
build_syl_ngram_lm.py

Build a SYLLABLE-level n-gram LM from the same training text corpus as
build_char_lm.py, but tokenizing with sylbreak first.

Why a syllable LM in addition to the char LM:
  - Char LM only sees ~3-char context (sparse at 4-gram order).
  - Syllable LM at 3-gram sees ~3 syllables ≈ 9-12 chars of context,
    which catches "this character substitution produces a non-word"
    errors that the char LM can't see.

Output is a JSON compatible with the same CharNGramLM.load() interface
used by ctc_lm_decode.py — the LM doesn't care if tokens are chars or
syllables, only that lookups are consistent.

Usage:
    python build_syl_ngram_lm.py --n 3 --out syl_lm_3gram.json
"""

import argparse
import io
import json
import sys
from pathlib import Path
from typing import List

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from build_char_lm import (
    collect_appen_train_labels, collect_alexbeatson_labels,
    collect_bhsd_labels, collect_synthetic_labels, collect_nrc_labels,
)
from syllable_tokenizer import syllabify

BOS = "<s>"
EOS = "</s>"


def build_ngram_lm_from_tokens(token_seqs: List[List[str]], n: int) -> dict:
    """n-gram LM with add-1 smoothing — same format as build_char_lm.build_ngram_lm.

    Args:
        token_seqs: list of token sequences (each a list of syllables)
        n: n-gram order
    """
    context_counts: dict = {}
    token_set: set = set()

    for tokens in token_seqs:
        padded = [BOS] * (n - 1) + tokens + [EOS]
        token_set.update(tokens)
        for i in range(n - 1, len(padded)):
            context = tuple(padded[i - (n - 1): i])
            tok = padded[i]
            key_str = "␟".join(context)
            if key_str not in context_counts:
                context_counts[key_str] = {"total": 0, "chars": {}}
            context_counts[key_str]["chars"][tok] = \
                context_counts[key_str]["chars"].get(tok, 0) + 1
            context_counts[key_str]["total"] += 1

    return {
        "n": n,
        "vocab_size": len(token_set) + 2,  # + BOS + EOS
        "contexts": context_counts,
        "num_contexts": len(context_counts),
        "num_source_lines": len(token_seqs),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=3,
                        help="n-gram order. 3 recommended for syllable LM "
                             "(each syllable ≈ 3 chars so 3-gram ≈ 9-char context)")
    parser.add_argument("--out", type=str, default="syl_lm_3gram.json")
    parser.add_argument("--synthetic-index", type=str, default=None)
    parser.add_argument("--include-nrc", action="store_true")
    parser.add_argument("--alex-limit", type=int, default=None)
    args = parser.parse_args()

    print("Collecting labels (same sources as char LM, excludes APPEN_TEST_SET)...")
    sources = []
    for name, fn in [
        ("Appen train", lambda: collect_appen_train_labels()),
        ("alexbeatson", lambda: collect_alexbeatson_labels(limit=args.alex_limit)),
        ("BHSD",        lambda: collect_bhsd_labels()),
    ]:
        rows = fn()
        print(f"  {name:<12s}: {len(rows)} lines")
        sources.extend(rows)

    if args.synthetic_index:
        synth = collect_synthetic_labels(Path(args.synthetic_index))
        print(f"  synthetic   : {len(synth)} lines")
        sources.extend(synth)

    if args.include_nrc:
        nrc = collect_nrc_labels()
        print(f"  NRC dates   : {len(nrc)} lines")
        sources.extend(nrc)

    print(f"\nTotal label lines: {len(sources)}")
    if not sources:
        sys.exit("ERROR: no labels collected")

    # Syllabify each line (sylbreak handles NFC internally)
    print("Syllabifying...")
    token_seqs = [syllabify(line) for line in sources]
    n_tokens = sum(len(seq) for seq in token_seqs)
    unique_syls = len({s for seq in token_seqs for s in seq})
    print(f"  total syllables     : {n_tokens:,}")
    print(f"  unique syllables    : {unique_syls:,}")
    print(f"  avg syllables/line  : {n_tokens / max(1, len(token_seqs)):.1f}")

    print(f"\nBuilding {args.n}-gram LM...")
    lm = build_ngram_lm_from_tokens(token_seqs, n=args.n)
    print(f"  distinct contexts   : {lm['num_contexts']:,}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(lm, f, ensure_ascii=False)
    print(f"\nSaved to: {args.out}")


if __name__ == "__main__":
    main()
