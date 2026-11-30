"""
build_char_lm.py

Build a character n-gram language model from all available training text
labels (Appen train + alex + BHSD + synthetic + NRC + VG-LC labels if present).

Writes a compact JSON file that ctc_lm_decode.py consumes at inference time.

The LM is intentionally NOT trained on APPEN_TEST_SET — doing so would leak
test labels into the "linguistic prior" and inflate our numbers.

Usage:
    python build_char_lm.py --n 4 --out char_lm_4gram.json

    # If you want to include synthetic receipts text (from a generation run):
    python build_char_lm.py --n 4 \
        --synthetic-index /workspace/synthetic_receipts/index.json \
        --out char_lm_4gram.json
"""

import argparse
import io
import json
import math
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import List

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from config import (
    ALEXBEATSON_GT_DIR, APPEN_LABELS_DIR, APPEN_TRAIN_SET,
    BHSD_LABELS_XLSX,
)


BOS = "<s>"
EOS = "</s>"


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def collect_appen_train_labels() -> List[str]:
    labels = []
    for name in sorted(APPEN_TRAIN_SET):
        p = Path(APPEN_LABELS_DIR) / f"{name}.json"
        with p.open(encoding="utf-8") as f:
            d = json.load(f)
        for shape in d["shapes"]:
            t = _norm(shape.get("label", ""))
            if t:
                labels.append(t)
    return labels


def collect_alexbeatson_labels(limit: int = None) -> List[str]:
    labels = []
    gt_dir = Path(ALEXBEATSON_GT_DIR)
    if not gt_dir.exists():
        print(f"[skip] alexbeatson GT dir not found: {gt_dir}")
        return labels
    files = sorted(gt_dir.glob("*.gt.txt"))
    if limit:
        files = files[:limit]
    for f in files:
        try:
            t = _norm(f.read_text(encoding="utf-8"))
            if t:
                labels.append(t)
        except Exception:
            continue
    return labels


def collect_bhsd_labels() -> List[str]:
    labels = []
    p = Path(BHSD_LABELS_XLSX)
    if not p.exists():
        print(f"[skip] BHSD xlsx not found: {p}")
        return labels
    try:
        from openpyxl import load_workbook
        wb = load_workbook(p, read_only=True, data_only=True)
        for sheet in wb.worksheets:
            for row in sheet.iter_rows(values_only=True):
                for cell in row:
                    if isinstance(cell, str):
                        t = _norm(cell)
                        if t and len(t) > 2:
                            labels.append(t)
    except Exception as e:
        print(f"[skip] BHSD read failed: {e}")
    return labels


def collect_synthetic_labels(index_json: Path) -> List[str]:
    if not index_json.exists():
        print(f"[skip] synthetic index not found: {index_json}")
        return []
    with index_json.open(encoding="utf-8") as f:
        data = json.load(f)
    return [_norm(e["text"]) for e in data if e.get("text")]


def collect_nrc_labels(token: str = None) -> List[str]:
    """Read NRC labels from HuggingFace — only works on Vast with HF_TOKEN set."""
    import os
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        print("[skip] NRC — no HF_TOKEN set")
        return []
    try:
        from huggingface_hub import hf_hub_download
        label_path = hf_hub_download(
            "PyaeLinn/myNRC-OCR_Sample-Dataset", "label.txt",
            repo_type="dataset", token=token,
        )
        labels = []
        with open(label_path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 2:
                    parts = line.rstrip("\n").rsplit(None, 1)
                if len(parts) == 2:
                    t = _norm(parts[1])
                    if t:
                        labels.append(t)
        return labels
    except Exception as e:
        print(f"[skip] NRC read failed: {e}")
        return []


def build_ngram_lm(labels: List[str], n: int) -> dict:
    """Build an n-gram char LM with Laplace (add-1) smoothing.

    Store conditional probabilities P(c | context) as log probs.

    Encoded structure for JSON:
        {
          "n": 4,
          "vocab_size": 180,
          "contexts": {
              "<context_str>": {
                  "total": 123,
                  "chars": {"<char>": count, ...}
              }
              ...
          }
        }

    At decode time, log P(char | context) = log((count + 1) / (total + vocab_size))
    for fallback to shorter contexts if the full-length context is missing.
    """
    # Count all n-grams and context occurrences
    context_counts: dict = {}
    char_set: set = set()

    for text in labels:
        # Pad with BOS/EOS so word-start/word-end positions get LM mass
        padded = [BOS] * (n - 1) + list(text) + [EOS]
        char_set.update(text)
        for i in range(n - 1, len(padded)):
            context = tuple(padded[i - (n - 1): i])
            ch = padded[i]
            key = "".join(c if c not in (BOS, EOS) else c for c in context)
            # Use a tuple-joined string as key for JSON serializability
            key_str = "␟".join(context)  # unit-separator between tokens
            if key_str not in context_counts:
                context_counts[key_str] = {"total": 0, "chars": {}}
            context_counts[key_str]["chars"][ch] = \
                context_counts[key_str]["chars"].get(ch, 0) + 1
            context_counts[key_str]["total"] += 1

    return {
        "n": n,
        "vocab_size": len(char_set) + 2,  # + BOS + EOS
        "contexts": context_counts,
        "num_contexts": len(context_counts),
        "num_source_lines": len(labels),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=4,
                        help="n-gram order (4 recommended for character LM)")
    parser.add_argument("--out", type=str, default="char_lm_4gram.json")
    parser.add_argument("--synthetic-index", type=str, default=None,
                        help="Path to synthetic receipts index.json (adds those labels)")
    parser.add_argument("--include-nrc", action="store_true",
                        help="Pull NRC labels from HF (requires HF_TOKEN)")
    parser.add_argument("--alex-limit", type=int, default=None,
                        help="Cap number of alexbeatson gt files (speed)")
    args = parser.parse_args()

    print("Collecting labels from training sources (NOT APPEN_TEST_SET)...")
    sources = []

    appen = collect_appen_train_labels()
    print(f"  Appen train:  {len(appen)} lines")
    sources.extend(appen)

    alex = collect_alexbeatson_labels(limit=args.alex_limit)
    print(f"  alexbeatson:  {len(alex)} lines")
    sources.extend(alex)

    bhsd = collect_bhsd_labels()
    print(f"  BHSD:         {len(bhsd)} lines")
    sources.extend(bhsd)

    if args.synthetic_index:
        synth = collect_synthetic_labels(Path(args.synthetic_index))
        print(f"  synthetic:    {len(synth)} lines")
        sources.extend(synth)

    if args.include_nrc:
        nrc = collect_nrc_labels()
        print(f"  NRC dates:    {len(nrc)} lines")
        sources.extend(nrc)

    print(f"\nTotal label lines: {len(sources)}")
    if not sources:
        sys.exit("ERROR: no labels collected")

    print(f"Building {args.n}-gram LM...")
    lm = build_ngram_lm(sources, args.n)
    print(f"  Unique contexts: {lm['num_contexts']}")
    print(f"  Char vocab:      {lm['vocab_size']}")

    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(lm, f, ensure_ascii=False)
    size_mb = out_path.stat().st_size / 1e6
    print(f"\nSaved to {out_path.resolve()}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
