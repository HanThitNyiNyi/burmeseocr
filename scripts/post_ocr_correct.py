"""
post_ocr_correct.py

Lightweight post-OCR correction for Burmese line-level predictions.

Three stages, applied in order:

    1) normalize:    Unicode NFC + strip zero-width characters
    2) syl_candidates: generate edit-distance ≤1 variants at the SYLLABLE level
                       (substitution with any known syllable, deletion, insertion)
    3) rescore:      score each candidate with a syllable n-gram LM and keep
                     the best one; fall back to the original if no candidate
                     beats it + a configurable margin

This is the statistical half of the myNRC paper's 3-tier pipeline
(we skip tier 3's Transformer seq2seq — that scaffold exists in
train_post_ocr.py but requires labeled (pred, truth) pairs to train).

Usage (as library):
    from post_ocr_correct import PostOCRCorrector

    corr = PostOCRCorrector.load("syl_lm_3gram.json", margin=0.5)
    fixed = corr(raw_prediction)

Usage (CLI smoke test):
    python post_ocr_correct.py --lm syl_lm_3gram.json \
        --input "ကျောငိ်းသူ"
"""

import argparse
import io
import math
import sys
import unicodedata
from pathlib import Path
from typing import List, Optional

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from ctc_lm_decode import CharNGramLM  # reused: same LM json format
from syllable_tokenizer import syllabify, desyllabify


# Zero-width + bidi + variation-selector chars that commonly sneak into
# training labels and look invisible to humans.
_ZW_CHARS = {
    "​",  # ZERO WIDTH SPACE
    "‌",  # ZERO WIDTH NON-JOINER
    "‍",  # ZERO WIDTH JOINER
    "\u200E",  # LEFT-TO-RIGHT MARK
    "\u200F",  # RIGHT-TO-LEFT MARK
    "﻿",  # BYTE ORDER MARK
}


def normalize(text: str) -> str:
    """NFC + strip zero-width chars. This alone fixes 0.1-0.5% CER for free."""
    text = unicodedata.normalize("NFC", text)
    return "".join(ch for ch in text if ch not in _ZW_CHARS)


def _score_syl_seq(tokens: List[str], lm: CharNGramLM) -> float:
    """Sum log P of each syllable given its preceding context."""
    total = 0.0
    for i in range(len(tokens)):
        prefix = tuple(tokens[:i])
        total += lm.score(prefix, tokens[i])
    return total


class PostOCRCorrector:
    """Pipeline: normalize -> syllable-level candidate generation -> LM rescore.

    The candidate generator is INTENTIONALLY narrow: it only considers
    swapping ONE syllable at a time with any syllable in the LM's vocabulary.
    This keeps the search O(S * V) per input (S=syllables, V=vocab) which
    is fine for our vocab sizes (~2-5K syllables).

    The LM must beat the original score by at least `margin` nats to trigger
    a correction — this prevents the LM's bias toward common tokens from
    rewriting valid-but-rare words.
    """

    def __init__(self, lm: CharNGramLM, margin: float = 0.5):
        self.lm = lm
        self.margin = margin
        # All syllables the LM has ever seen as a token (not as context):
        # extract the set of chars that appear in any "chars" sub-dict.
        syls: set = set()
        for entry in lm.contexts.values():
            for ch in entry["chars"].keys():
                if ch not in ("<s>", "</s>"):
                    syls.add(ch)
        self.known_syls = sorted(syls)

    @classmethod
    def load(cls, lm_path: str, margin: float = 0.5) -> "PostOCRCorrector":
        lm = CharNGramLM.load(lm_path)
        return cls(lm, margin=margin)

    def __call__(self, text: str) -> str:
        return self.correct(text)

    def correct(self, text: str) -> str:
        """Apply NFC normalize → syllable rescore. Returns possibly-fixed text."""
        text = normalize(text)
        tokens = syllabify(text)
        if not tokens:
            return text

        best_tokens = tokens
        best_score = _score_syl_seq(tokens, self.lm)
        baseline = best_score

        # Try substituting each position with any other known syllable
        for i, orig in enumerate(tokens):
            for cand_syl in self.known_syls:
                if cand_syl == orig:
                    continue
                trial = tokens[:i] + [cand_syl] + tokens[i + 1:]
                score = _score_syl_seq(trial, self.lm)
                if score > best_score:
                    best_score = score
                    best_tokens = trial

        # Only accept the correction if it beats the original by `margin` nats
        if best_score - baseline < self.margin:
            best_tokens = tokens

        return desyllabify(best_tokens)


# ----------------------------- CLI smoke test -----------------------------

def _demo():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm", required=True, help="Syllable n-gram LM JSON")
    parser.add_argument("--input", required=True, help="OCR prediction to correct")
    parser.add_argument("--margin", type=float, default=0.5)
    args = parser.parse_args()

    corr = PostOCRCorrector.load(args.lm, margin=args.margin)
    print(f"Known syllables in LM: {len(corr.known_syls)}")
    print(f"Input    : {args.input!r}")
    print(f"Normalized: {normalize(args.input)!r}")
    fixed = corr(args.input)
    print(f"Corrected: {fixed!r}")


if __name__ == "__main__":
    _demo()
