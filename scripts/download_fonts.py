"""
Auto-download free Burmese fonts for synthetic_receipts.py.

Downloads to scripts/fonts/printed/ and scripts/fonts/handwritten/.

Sources:
  - Noto Sans Myanmar (SIL OFL, Google Fonts)
  - Padauk (SIL OFL, SIL International)
  - These two alone give us printed-text coverage

For HANDWRITTEN Burmese fonts we can't reliably auto-download — options
exist but hosting is patchy. We fall back to using Padauk Italic + heavy
distortion in the generator to approximate handwriting if the handwritten
folder is empty.

Usage:
    python download_fonts.py
"""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRINTED_DIR = HERE / "fonts" / "printed"
HANDWRITTEN_DIR = HERE / "fonts" / "handwritten"


# ---- Direct TTF download URLs (from GitHub mirrors of official repos) ----
FONT_SOURCES = [
    # (target_dir, name, url)
    (PRINTED_DIR, "NotoSansMyanmar-Regular.ttf",
     "https://raw.githubusercontent.com/google/fonts/main/ofl/notosansmyanmar/NotoSansMyanmar%5Bwdth%2Cwght%5D.ttf"),
    (PRINTED_DIR, "Padauk-Regular.ttf",
     "https://raw.githubusercontent.com/google/fonts/main/ofl/padauk/Padauk-Regular.ttf"),
    (PRINTED_DIR, "Padauk-Bold.ttf",
     "https://raw.githubusercontent.com/google/fonts/main/ofl/padauk/Padauk-Bold.ttf"),
    # One font that often reads as "handwritten-ish" for Burmese is the italic
    # style of some printed fonts. We'll treat Padauk as emergency fallback for
    # handwritten rendering if HW folder is empty.
]


def download_file(url: str, dest: Path) -> bool:
    try:
        print(f"  Downloading {dest.name}...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        dest.write_bytes(data)
        print(f"    OK ({len(data)/1024:.0f} KB)")
        return True
    except Exception as e:
        print(f"    FAILED: {e}")
        return False


def main():
    PRINTED_DIR.mkdir(parents=True, exist_ok=True)
    HANDWRITTEN_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading printed Burmese fonts...")
    successes = 0
    for target_dir, name, url in FONT_SOURCES:
        dest = target_dir / name
        if dest.exists():
            print(f"  {name} already exists, skipping.")
            successes += 1
            continue
        if download_file(url, dest):
            successes += 1

    print()
    print(f"Printed fonts: {successes}/{len(FONT_SOURCES)} downloaded")
    print(f"Printed dir:     {PRINTED_DIR}")
    print(f"Handwritten dir: {HANDWRITTEN_DIR}  (empty — see below)")
    print()

    # Check what we ended up with
    printed_ttfs = list(PRINTED_DIR.glob("*.ttf"))
    handwritten_ttfs = list(HANDWRITTEN_DIR.glob("*.ttf"))

    print(f"Fonts now present: {len(printed_ttfs)} printed, {len(handwritten_ttfs)} handwritten")

    if not handwritten_ttfs:
        print()
        print("=" * 70)
        print("NOTE: no handwritten Burmese fonts available for auto-download.")
        print("=" * 70)
        print("The synthetic generator WILL STILL WORK — it will fall back to")
        print("using printed fonts for handwritten fields and apply heavier")
        print("distortion (rotation, ink color jitter, noise) to approximate")
        print("hand-drawn appearance.")
        print()
        print("For more realistic handwriting, manually add .ttf files to:")
        print(f"  {HANDWRITTEN_DIR}")
        print()
        print("Potential free sources (verify licenses):")
        print("  - Search 'Burmese handwriting font' on GitHub / fontspace")
        print("  - 'Masterpiece Spring Revolution' (various hosts)")
        print("  - Myanmar NLP GitHub repos sometimes include handwriting fonts")
        print()


if __name__ == "__main__":
    main()
