"""
nrc_glyph_extract.py

Segment handwritten NRC date images into per-character crops and build a
labeled glyph bank. Output layout:

    glyph_bank/
      myanmar_digit_0/   # ၀
        00001.png
        00002.png
        ...
      myanmar_digit_1/   # ၁
      ...
      myanmar_digit_9/   # ၉
      dot/               # . separator
      index.json         # {char: [filename, ...]}

The glyph bank is consumed by synthetic_receipts.py to render dates/prices
with real handwritten strokes instead of printed-font-with-degradation.

Input: HF dataset PyaeLinn/myNRC-OCR_Sample-Dataset
  - 9,661 handwritten date images at 1550x162 (grayscale)
  - label.txt maps images to Burmese-digit date strings like "၃.၆.၁၉၉၅"

Approach:
  For each image:
    1. Binarize (ink is dark, paper is light)
    2. Vertical projection → find contiguous ink regions ("characters")
    3. Match rightmost N regions to the N characters in the label
       (receipt lines usually have printed prefix + handwritten value right-aligned)
    4. Crop each region, save under glyph_bank/<char_name>/<id>.png

Usage:
    python nrc_glyph_extract.py --out /workspace/glyph_bank
"""

import argparse
import io
import json
import os
import sys
import unicodedata
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


BURMESE_DIGITS = "၀၁၂၃၄၅၆၇၈၉"  # U+1040..U+1049

# Character → folder name mapping (since "." can't be a folder name cleanly)
CHAR_TO_FOLDER = {d: f"myanmar_digit_{i}" for i, d in enumerate(BURMESE_DIGITS)}
CHAR_TO_FOLDER["."] = "dot"


def binarize(img: Image.Image, threshold: int = 150) -> np.ndarray:
    """Return a boolean mask where True = ink pixel."""
    arr = np.array(img.convert("L"))
    return arr < threshold


def find_regions(mask: np.ndarray, min_ink: int = 2, min_gap: int = 3) -> List[Tuple[int, int]]:
    """Find contiguous columns of ink via vertical projection.

    Returns a list of (x_start, x_end) tuples, one per character-like region.
    `min_ink` = per-column ink pixel count to consider "has ink".
    `min_gap` = minimum consecutive empty columns to split regions.
    """
    col_sum = mask.sum(axis=0)
    has_ink = col_sum >= min_ink

    regions = []
    in_region = False
    start = 0
    empty_run = 0

    for x in range(len(has_ink)):
        if has_ink[x]:
            if not in_region:
                start = x
                in_region = True
            empty_run = 0
        else:
            if in_region:
                empty_run += 1
                if empty_run >= min_gap:
                    regions.append((start, x - empty_run + 1))
                    in_region = False
                    empty_run = 0

    if in_region:
        regions.append((start, len(has_ink)))

    return regions


def extract_from_image(img: Image.Image, label: str,
                       min_region_w: int = 8, max_region_w: int = 200
                       ) -> List[Tuple[str, Image.Image]]:
    """Return list of (char, crop_img) pairs for one NRC line.

    Returns empty list if segmentation doesn't match expected char count.
    """
    label = unicodedata.normalize("NFC", label).strip()
    expected_chars = list(label)
    n_expected = len(expected_chars)
    if n_expected == 0:
        return []

    mask = binarize(img)
    regions = find_regions(mask)

    # Reject if too few regions detected
    if len(regions) < n_expected:
        return []

    # Take rightmost n_expected regions (handwritten portion is usually right-aligned)
    regions = regions[-n_expected:]

    # Validate region widths
    for x1, x2 in regions:
        if not (min_region_w <= (x2 - x1) <= max_region_w):
            return []

    # Crop each region (full image height, slight horizontal padding)
    H = mask.shape[0]
    pad = 4
    W = mask.shape[1]
    crops = []
    for (x1, x2), ch in zip(regions, expected_chars):
        if ch not in CHAR_TO_FOLDER:
            continue  # unknown char, skip
        crop_box = (max(0, x1 - pad), 0, min(W, x2 + pad), H)
        crop = img.crop(crop_box)
        crops.append((ch, crop))

    return crops


def extract_all(out_dir: Path, token: str, max_images: int = None) -> dict:
    """Iterate the HF dataset, extract glyphs, save to out_dir."""
    from datasets import load_dataset

    print("Loading dataset...")
    ds = load_dataset("PyaeLinn/myNRC-OCR_Sample-Dataset", token=token)["train"]
    print(f"  {len(ds)} images")

    # Read label.txt from HF cache
    from huggingface_hub import hf_hub_download
    label_path = hf_hub_download("PyaeLinn/myNRC-OCR_Sample-Dataset", "label.txt",
                                  repo_type="dataset", token=token)
    with open(label_path, encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    print(f"  {len(lines)} label lines")

    # label.txt order should match dataset iteration order (HF sorts filenames)
    if len(lines) != len(ds):
        print(f"WARN: {len(lines)} labels vs {len(ds)} images — may misalign")

    out_dir = Path(out_dir)
    for folder in CHAR_TO_FOLDER.values():
        (out_dir / folder).mkdir(parents=True, exist_ok=True)

    char_counts = {ch: 0 for ch in CHAR_TO_FOLDER}
    rejected = 0
    processed = 0

    limit = min(max_images or len(ds), len(ds), len(lines))
    for i in range(limit):
        img = ds[i]["image"]
        label_line = lines[i]
        # label.txt format: <filepath>\t<label>
        parts = label_line.split("\t")
        if len(parts) != 2:
            parts = label_line.rsplit(None, 1)
        if len(parts) != 2:
            rejected += 1
            continue
        label = parts[1].strip()

        crops = extract_from_image(img, label)
        if not crops:
            rejected += 1
            continue

        processed += 1
        for ch, crop in crops:
            folder = CHAR_TO_FOLDER[ch]
            idx = char_counts[ch]
            crop.save(out_dir / folder / f"{idx:06d}.png")
            char_counts[ch] = idx + 1

        if (i + 1) % 500 == 0:
            print(f"  processed {i+1}/{limit}  rejected={rejected}  "
                  f"total_crops={sum(char_counts.values())}")

    # Write index
    index = {ch: char_counts[ch] for ch in CHAR_TO_FOLDER}
    with (out_dir / "index.json").open("w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    print(f"\n=== Glyph bank complete ===")
    print(f"  Processed: {processed}/{limit}  (rejected {rejected} due to segmentation mismatch)")
    print(f"  Total crops: {sum(char_counts.values())}")
    for ch, n in char_counts.items():
        print(f"    {ch:20s}  {n:5d} crops")

    return index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/workspace/glyph_bank",
                        help="Output directory for glyph bank")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Limit for testing (default: all 9661)")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"),
                        help="HF token (or set $HF_TOKEN)")
    args = parser.parse_args()

    if not args.token:
        print("ERROR: --token or $HF_TOKEN required")
        sys.exit(1)

    extract_all(Path(args.out), token=args.token, max_images=args.max_images)


if __name__ == "__main__":
    main()
