"""
syllable_tokenizer.py

Rule-based Burmese syllable segmentation (sylbreak algorithm from
Ye Kyaw Thu, 2016) + SyllableVocab for integer-encoding syllables.

The sylbreak rule:
    A syllable starts at an onset consonant that is NOT preceded by the
    stacked-consonant symbol (U+1039 ္) AND NOT followed by aThat (U+103A ်)
    or the stacked-consonant symbol. Each such onset gets a space inserted
    before it; splitting on whitespace then yields syllable groups.

    This is the exact regex used in https://github.com/ye-kyaw-thu/sylbreak

Reference:
    Aung, Thu, Oo 2024 — "myOCR: Optical Character Recognition for
    Myanmar language with Post-OCR Error Correction" (iSAI-NLP 2024).
    They use sylbreak for tokenizing Post-OCR correction training data.

Vocab:
    indices 0 .. N-1  = unique syllables from training corpus
    index   N          = BOS
    index   N + 1      = EOS
    index   N + 2      = UNK (for unseen syllables at inference)
    PAD                 = 0 (special: unused by any text syllable; see note
                           in build_syllable_vocab.py)
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable, List, Optional


# --------------------------- sylbreak ---------------------------

_MY_CONSONANT = r"က-အ"
_ENGLISH = r"A-Za-z0-9"
_OTHER = r"ဣဤဥဦဧဪဿ၌၍၏၀-၉၊။!-/:-@\[-`{-~\s"
_SS_SYMBOL = r"္"   # ္ stacked-consonant marker
_A_THAT = r"်"      # ် aThat

_SYLBREAK_PATTERN = re.compile(
    r"((?<!" + _SS_SYMBOL + r")[" + _MY_CONSONANT + r"](?![" + _A_THAT + _SS_SYMBOL + r"])"
    r"|[" + _OTHER + _ENGLISH + r"])",
    re.UNICODE,
)


_DELIM = "\t"  # unlikely to appear inside a line label


def syllabify(text: str) -> List[str]:
    """Return a list of syllable tokens for Burmese text.

    Non-Burmese characters (digits, English, punctuation, spaces) each
    become their own token — this matches sylbreak's behaviour and keeps
    the syllable vocabulary small while preserving all characters so the
    round-trip (syllabify → join) yields the original string.
    """
    text = unicodedata.normalize("NFC", text)
    # Insert the delimiter before each syllable-initial character, then split.
    # Tab is used so that actual-space characters in the input remain as
    # their own tokens rather than being swallowed by split().
    spaced = _SYLBREAK_PATTERN.sub(_DELIM + r"\1", text)
    return [s for s in spaced.split(_DELIM) if s]


def desyllabify(tokens: Iterable[str]) -> str:
    """Join syllable tokens back into a Burmese character string.

    The paper's syllable output format uses underscores between syllables
    for readability; we join without any separator so the output can be
    compared directly to character-level ground truth.
    """
    return "".join(tokens)


# --------------------------- vocab ---------------------------

class SyllableVocab:
    """Integer-encoded syllable vocabulary.

    Layout (fixed):
        PAD = 0
        BOS = size - 3
        EOS = size - 2
        UNK = size - 1
        indices 1 .. size - 4   = regular syllables
    """

    PAD_IDX = 0

    def __init__(self, syllables: List[str]):
        # De-dup and sort for determinism
        unique = sorted(set(syllables))
        # Build mapping
        self.syl_to_idx = {"<pad>": 0}
        for i, s in enumerate(unique, start=1):
            self.syl_to_idx[s] = i
        self.bos_idx = len(self.syl_to_idx)
        self.eos_idx = self.bos_idx + 1
        self.unk_idx = self.eos_idx + 1
        self.syl_to_idx["<bos>"] = self.bos_idx
        self.syl_to_idx["<eos>"] = self.eos_idx
        self.syl_to_idx["<unk>"] = self.unk_idx
        self.idx_to_syl = {v: k for k, v in self.syl_to_idx.items()}
        self.size = len(self.syl_to_idx)

    @classmethod
    def load(cls, path: str) -> "SyllableVocab":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Reconstruct from the saved regular-syllable list
        regular = data["syllables"]
        v = cls(regular)
        return v

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "syllables": [s for s in self.syl_to_idx
                              if s not in ("<pad>", "<bos>", "<eos>", "<unk>")],
                "size": self.size,
                "bos_idx": self.bos_idx,
                "eos_idx": self.eos_idx,
                "unk_idx": self.unk_idx,
                "pad_idx": self.PAD_IDX,
            }, f, ensure_ascii=False, indent=2)

    def encode(self, text: str) -> List[int]:
        """Text -> syllabify -> integer indices (with UNK for unseen)."""
        return [self.syl_to_idx.get(s, self.unk_idx) for s in syllabify(text)]

    def decode(self, indices: Iterable[int]) -> str:
        """Integer indices -> joined Burmese character string (strips BOS/EOS/PAD/UNK)."""
        out = []
        for i in indices:
            if i in (self.PAD_IDX, self.bos_idx, self.eos_idx, self.unk_idx):
                continue
            syl = self.idx_to_syl.get(i, "")
            if syl:
                out.append(syl)
        return desyllabify(out)


# --------------------------- smoke test ---------------------------

if __name__ == "__main__":
    import sys, io
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

    tests = [
        "ထမင်းကြော်",
        "မြန်မာ နိုင်ငံ",
        "ကျသင့်ငွေ 120,000",
        "၁၅.၃.၂၀၂၃",
    ]
    for t in tests:
        syls = syllabify(t)
        print(f"input:    {t!r}")
        print(f"syllables: {syls}")
        print(f"rejoined:  {desyllabify(syls)!r}")
        print(f"match:     {desyllabify(syls) == unicodedata.normalize('NFC', t)}")
        print()

    # Vocab test
    syls_all = []
    for t in tests:
        syls_all.extend(syllabify(t))
    vocab = SyllableVocab(syls_all)
    print(f"Vocab size: {vocab.size}  (expected {len(set(syls_all)) + 4})")

    txt = tests[0]
    ids = vocab.encode(txt)
    back = vocab.decode(ids)
    print(f"Round-trip: {txt!r} -> {ids} -> {back!r}")
    assert back == unicodedata.normalize("NFC", txt), "Round-trip failed"
    print("Smoke test passed.")
