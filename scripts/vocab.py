"""
Vocabulary builder for yayshay CRNN.

Scans all training-label sources and produces a canonical character set + index
mapping used by the CTC head. Reserves index 0 for the CTC blank token.

Usage:
    python vocab.py            # build from data and save vocab.json
    python vocab.py --inspect  # inspect existing vocab.json

Outputs:
    yayshay_dataset/scripts/vocab.json
"""

import io
import json
import os
import sys
import unicodedata
from collections import Counter
from pathlib import Path

# Force UTF-8 stdout on Windows (default is cp1252 which can't print Burmese)
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", line_buffering=True)

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = Path(__file__).resolve().parent / "vocab.json"

# --- Label sources we scan ---

ALEXBEATSON_GT_DIR  = ROOT / "02_printed_docs" / "cleaned" / "gt"
APPEN_LABELS_DIR    = ROOT / "01_appen_bills" / "labels"
HANDWRITING_DIR     = ROOT / "03_handwritten_chars" / "handwriting_chars"

# --- Burmese-specific character ranges (for reference / filtering) ---

MYANMAR_BLOCK      = (0x1000, 0x109F)
MYANMAR_EXT_A      = (0xAA60, 0xAA7F)
MYANMAR_EXT_B      = (0xA9E0, 0xA9FF)

# --- Characters we FORCE into the vocab regardless of training data ---
# Receipts contain English brand names ("KBZPay", "MAX MART"), digits with
# commas, dates, phone numbers, etc. We include the full printable ASCII
# alphabet + common punctuation so the model has output slots for them even
# before we see many training examples. Undertrained but reservable.

REQUIRED_CHARS = (
    "0123456789"                                                # ASCII digits
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"                                # upper
    "abcdefghijklmnopqrstuvwxyz"                                # lower
    " "                                                          # space
    ".,:;!?'\""                                                  # sentence punct
    "-+=/*%&@#$^~_|\\<>"                                         # math / symbols
    "()[]{}"                                                     # brackets
)


def normalize(text: str) -> str:
    """Canonicalize text before scanning: NFC + strip zero-width characters."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("​", "").replace("‌", "")
    return text


def scan_alexbeatson() -> Counter:
    """Scan all .gt.txt files in the alexbeatson cleaned folder."""
    chars = Counter()
    if not ALEXBEATSON_GT_DIR.exists():
        print(f"  [skip] alexbeatson gt dir not found: {ALEXBEATSON_GT_DIR}")
        return chars

    files = list(ALEXBEATSON_GT_DIR.glob("*.gt.txt"))
    print(f"  Scanning {len(files)} alexbeatson .gt.txt files ...")
    for p in files:
        try:
            text = normalize(p.read_text(encoding="utf-8"))
            chars.update(text)
        except (UnicodeDecodeError, OSError):
            pass
    return chars


def scan_appen_labels() -> Counter:
    """Scan all Appen LabelMe JSON files for text labels in 'shapes'."""
    chars = Counter()
    if not APPEN_LABELS_DIR.exists():
        print(f"  [skip] Appen labels dir not found: {APPEN_LABELS_DIR}")
        return chars

    files = list(APPEN_LABELS_DIR.glob("*.json"))
    print(f"  Scanning {len(files)} Appen JSON label files ...")
    for p in files:
        try:
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            for shape in data.get("shapes", []):
                label = normalize(shape.get("label", ""))
                chars.update(label)
        except (json.JSONDecodeError, OSError):
            pass
    return chars


# Pseudo-labels for handwritten character classes (folder name -> unicode char).
# Covers digits and the most common Burmese consonants in this dataset.
# For classes we can't confidently map to a single character, we skip them from
# the vocab contribution (they'll still be useful as training samples once we
# composite them — the folder name doesn't have to be a label).
HANDWRITING_FOLDER_TO_CHAR = {
    # Digits
    "0": "၀", "1": "၁", "2": "၂", "3": "၃", "4": "၄",
    "5": "၅", "6": "၆", "7": "၇", "8": "၈", "9": "၉",
    # Common consonants (approximate romanizations from the dataset)
    "ka_kji":          "က",   # U+1000
    "kha_khway":       "ခ",   # U+1001
    "ga_nge":          "ဂ",   # U+1002
    "ga_khi":          "ဃ",   # U+1003
    "nga":             "င",   # U+1004
    "sah_lone":        "စ",   # U+1005
    "hsa_lain":        "ဆ",   # U+1006
    "za_kwear":        "ဇ",   # U+1007
    "za_myin_hsware":  "ဈ",   # U+1008
    "nya_kyi":         "ဉ",   # U+1009 (small nya)
    "ta_thun_lyin_chate": "ဋ", # U+100B
    "hta_wun_beare":   "ဌ",   # U+100C
    "da_yin_kout":     "ဍ",   # U+100D
    "da_yay_hmote":    "ဎ",   # U+100E
    "na_kji":          "ဏ",   # U+100F
    "ta_wun_pu":       "တ",   # U+1010
    "hta_hsin_htu":    "ထ",   # U+1011
    "da_htway":        "ဒ",   # U+1012
    "da_out_chite":    "ဓ",   # U+1013
    "na_ngear":        "န",   # U+1014
    "pa_sout":         "ပ",   # U+1015
    "pfa_u_htoat":     "ဖ",   # U+1016
    "ba_htoat_chite":  "ဗ",   # U+1017
    "ba_kone":         "ဘ",   # U+1018
    "ma":              "မ",   # U+1019
    "yah_pet_let":     "ယ",   # U+101A
    "yah_kout":        "ရ",   # U+101B
    "la":              "လ",   # U+101C
    "wa":              "ဝ",   # U+101D
    "tha":             "သ",   # U+101E
    "ha":              "ဟ",   # U+101F
    "la_kji":          "ဠ",   # U+1020
    # Independent vowels and attached vowel symbols (coarse mapping)
    "e1":    "ေ",     # U+1031
    "e2":    "ဧ",     # U+1027
    "u1":    "ဥ",     # U+1025
    "u2":    "ဦ",     # U+1026
    "un":    "ဦ",     # same as u2 (may differ — approximate)
    "O":     "ဪ",     # U+102A (approximate)
    "Ah":    "အ",     # U+1021
    "Aha":   "ဤ",     # U+1024 (approximate)
    "au2":   "ေါ်",    # multi-char, we'll treat as individual later
    "au3":   "ော်",    # multi-char
    "ay2":   "ေ",     # U+1031 variant
    "eeare": "ဣ",     # U+1023 (approximate)
}


def scan_handwriting_classes() -> Counter:
    """Each handwritten class folder contributes its target character."""
    chars = Counter()
    if not HANDWRITING_DIR.exists():
        print(f"  [skip] handwriting dir not found: {HANDWRITING_DIR}")
        return chars

    folders = [p.name for p in HANDWRITING_DIR.iterdir() if p.is_dir()]
    print(f"  Scanning {len(folders)} handwriting class folders ...")
    mapped = 0
    for folder_name in folders:
        target = HANDWRITING_FOLDER_TO_CHAR.get(folder_name)
        if target:
            img_count = sum(1 for _ in (HANDWRITING_DIR / folder_name).glob("*.jpg"))
            # Split multi-char targets into individual chars (grapheme sequences)
            for ch in target:
                chars[ch] += img_count
            mapped += 1
    print(f"  {mapped}/{len(folders)} handwriting classes mapped to characters")
    return chars


def build_vocab(min_count: int = 1) -> dict:
    """Build the full vocabulary dict."""
    print("Scanning label sources ...")
    alex   = scan_alexbeatson()
    appen  = scan_appen_labels()
    hand   = scan_handwriting_classes()

    total = Counter()
    total.update(alex)
    total.update(appen)
    total.update(hand)

    # Filter very-rare characters (noise / artifacts)
    kept = {ch: n for ch, n in total.items() if n >= min_count}

    # Add REQUIRED_CHARS even if they don't appear in training data (count=0).
    # These are English letters/digits/punctuation needed for receipts.
    required_added = 0
    for ch in REQUIRED_CHARS:
        if ch not in kept:
            kept[ch] = 0
            required_added += 1
    print(f"  Added {required_added} REQUIRED chars not seen in training data")

    # Drop stray control characters (newlines leaked from labels, etc.)
    # Receipts are one-line-per-example; \n should never be in a line label.
    stray = {"\n", "\r", "\t"}
    for ch in stray:
        kept.pop(ch, None)

    # Deterministic ordering: Unicode codepoint ascending.
    ordered = sorted(kept.keys(), key=ord)

    # Index 0 reserved for CTC blank
    char_to_idx = {}
    idx_to_char = {}
    char_to_idx["<blank>"] = 0
    idx_to_char[0] = "<blank>"
    for i, ch in enumerate(ordered, start=1):
        char_to_idx[ch] = i
        idx_to_char[i] = ch

    return {
        "char_to_idx": char_to_idx,
        "idx_to_char": {str(k): v for k, v in idx_to_char.items()},  # JSON-safe
        "size": len(char_to_idx),
        "counts": {ch: total[ch] for ch in ordered},
        "sources": {
            "alexbeatson_unique_chars": len(alex),
            "appen_unique_chars":       len(appen),
            "handwriting_unique_chars": len(hand),
        },
    }


def inspect(path: Path) -> None:
    with path.open("r", encoding="utf-8") as f:
        v = json.load(f)
    print(f"Vocab at: {path}")
    print(f"Total size (incl. blank): {v['size']}")
    print()
    print("Source breakdown:")
    for k, n in v["sources"].items():
        print(f"  {k}: {n}")
    print()
    print("Top 30 most-frequent characters:")
    sorted_chars = sorted(v["counts"].items(), key=lambda x: -x[1])
    for ch, n in sorted_chars[:30]:
        print(f"  U+{ord(ch):04X}  {ch!r:>6}  {n:>8,}")
    print()
    print("Example mapping entries:")
    for ch, idx in list(v["char_to_idx"].items())[:10]:
        print(f"  {idx:>4} ->  {ch!r}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--inspect":
        if not OUT_PATH.exists():
            print(f"ERROR: {OUT_PATH} not found. Run without --inspect first.")
            sys.exit(1)
        inspect(OUT_PATH)
        return

    v = build_vocab(min_count=1)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(v, f, ensure_ascii=False, indent=2)
    print()
    print(f"Saved vocab to: {OUT_PATH}")
    print(f"Vocabulary size (including <blank>): {v['size']}")
    print(f"Sources: {v['sources']}")


if __name__ == "__main__":
    main()
