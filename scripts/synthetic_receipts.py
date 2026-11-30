"""
synthetic_receipts.py

Generate synthetic Myanmar receipt line images with ground-truth labels,
designed to match the distribution of real Appen bill lines.

CONTENT SOURCES (v3 — Appen-mined + NRC glyphs):
    - Line patterns & vocab mined from APPEN_TRAIN_SET (via appen_templates)
      — real labels, separators, voucher templates, footer phrases
    - Hand-curated vocab pools for breadth (items, cities, brands)
    - NRC handwritten digit glyphs for Burmese numerals (if glyph_bank/ exists)

RENDERING:
    - Printed lines: Myanmar TTF fonts (Noto Sans Myanmar, Padauk)
    - Handwritten lines: TTF fonts (fonts/handwritten/) OR fallback to printed
      with heavier distortion if no HW fonts present
    - Burmese digits in handwritten mode: real NRC glyph crops composited
      horizontally, if --glyph-bank points to a valid bank

USAGE:
    # Demo 10 samples
    python synthetic_receipts.py --demo --count 10 --out ./demo_output

    # Full training set with glyph bank
    python synthetic_receipts.py --generate --count 30000 \
        --out /workspace/synthetic_receipts \
        --glyph-bank /workspace/glyph_bank
"""

import argparse
import io
import json
import os
import random
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from appen_templates import mine_pools


# =============================================================================
# Config
# =============================================================================

HERE = Path(__file__).resolve().parent
PRINTED_FONT_DIR = HERE / "fonts" / "printed"
HANDWRITTEN_FONT_DIR = HERE / "fonts" / "handwritten"

IMG_HEIGHT = 32
IMG_MIN_WIDTH = 48
IMG_MAX_WIDTH = 800

HANDWRITTEN_PROB = 0.60
BURMESE_DIGITS_PROB = 0.35  # Fraction of digit values rendered in Burmese numerals

BURMESE_DIGIT_MAP = {str(i): chr(0x1040 + i) for i in range(10)}
BURMESE_DIGITS = "၀၁၂၃၄၅၆၇၈၉"


# =============================================================================
# Content pools — hand-curated breadth vocabulary (augmented by Appen mining)
# =============================================================================

# ---- English brand components (appear on hybrid receipts) ----
EN_BRANDS = [
    "SNOW", "KSK", "SHWE", "THUKHA", "MEGA", "CITY", "SUPER", "GOLDEN",
    "SILVER", "PEARL", "RUBY", "DIAMOND", "STAR", "SUN", "MOON", "LOTUS",
    "ROYAL", "GRAND", "NEW", "FRESH", "PREMIER", "MANDALAR", "YANGON",
    "AYE", "SEIN", "MAX", "THAR", "SHIN", "ELITE",
]
EN_SUFFIXES = [
    "EXPRESS", "ONLINE", "STORE", "MART", "SHOP", "TRADING", "COMPANY",
    "ENTERPRISE", "SERVICES", "SOLUTIONS", "SUPPLY", "MARKET", "CENTER",
    "HOUSE", "GROUP", "CO.LTD",
]

# ---- Burmese content pools ----
MY_NAME_PREFIXES = [
    "ရွှေ", "ငွေ", "စိန်", "ကျောက်", "လောကနတ်", "သံလွင်", "ပြည့်စုံ",
    "မြေ", "ဧရာ", "သံဃာ", "ဗန်းမော်", "ပြည်", "စိန်စိန်",
]
MY_BUSINESS_CATS = [
    "ကုန်မျိုးစုံရောင်းဝယ်ရေး", "ကုန်စုံဆိုင်", "မုန့်ဆိုင်", "ဆေးဆိုင်",
    "စားသောက်ဆိုင်", "လက်ဖက်ရည်ဆိုင်", "ပရိဘောဂဆိုင်", "အထည်ဆိုင်",
]
MY_ITEMS = [
    "ထမင်းကြော်", "ကော်ဖီ", "လက်ဖက်ရည်", "မုန့်", "ကြက်ဥ", "ပဲပြုတ်",
    "ခေါက်ဆွဲ", "အုန်းနို့", "သကြား", "ဆန်", "ဆား", "မျှစ်",
    "အဇိုလာ", "ဗလာ", "မှုတ်", "ဆီ", "ကြက်သား", "ဝက်သား",
    "ငါးပိ", "ဆိတ်သား", "ပဲ", "ငရုတ်သီး", "ကြက်သွန်ဖြူ",
    "ဘာလာ", "လိမ္မော်သီး", "ပန်းသီး", "မုန်လာ", "ပလပ်စတစ်ဖလား",
]
MY_STREET_WORDS = [
    "လမ်း", "ရပ်ကွက်", "မြို့", "ဝန်း", "ဈေးလမ်း",
    "ကမ်းနားလမ်း", "မြောက်ပိုင်း", "တောင်ပိုင်း", "အရှေ့ပိုင်း",
]
MY_PERSON_NAMES = [
    "Htay Aung", "Mg Mg", "Aung Aung", "Zaw Min", "Kyaw Kyaw",
    "Thida", "Khin Hla", "Nilar",
]
EN_PAYMENT_METHODS = ["Cash", "Transfer", "KBZ Pay", "Wave Pay"]


# =============================================================================
# Glyph bank — composite real handwritten Burmese digits
# =============================================================================

class GlyphBank:
    """Loads NRC glyph crops from disk and composites them horizontally.

    Expected layout:
        glyph_bank/
            myanmar_digit_0/  00000.png 00001.png ...
            myanmar_digit_1/  ...
            ...
            dot/              00000.png ...
            index.json        {folder: count}
    """

    FOLDER_TO_CHAR = {
        "dot": ".",
        **{f"myanmar_digit_{i}": chr(0x1040 + i) for i in range(10)}
    }

    def __init__(self, root: Path):
        self.root = Path(root)
        self.cache: Dict[str, List[Path]] = {}
        self.available: bool = False
        self._load()

    def _load(self) -> None:
        if not self.root.exists():
            print(f"[glyphs] No glyph bank at {self.root} — Burmese digits will use PIL+TTF")
            return
        total = 0
        for folder, ch in self.FOLDER_TO_CHAR.items():
            fdir = self.root / folder
            if not fdir.exists():
                continue
            paths = sorted(fdir.glob("*.png"))
            if paths:
                self.cache[ch] = paths
                total += len(paths)
        if total > 0:
            self.available = True
            char_counts = {ch: len(p) for ch, p in self.cache.items()}
            print(f"[glyphs] Loaded {total} crops: {char_counts}")

    def can_render(self, text: str) -> bool:
        """True if every char in `text` has crops available."""
        if not self.available:
            return False
        return all(ch in self.cache for ch in text)

    def render(self, text: str, r: random.Random,
               target_h: int = 32,
               gap_px: Tuple[int, int] = (0, 4)) -> Image.Image:
        """Composite one glyph per char and return a single-line RGB image."""
        crops = []
        for ch in text:
            path = r.choice(self.cache[ch])
            g = Image.open(path).convert("L")
            # Resize to target height preserving aspect
            w, h = g.size
            scale = target_h / h
            new_w = max(1, int(round(w * scale)))
            g = g.resize((new_w, target_h), Image.Resampling.LANCZOS)
            crops.append(g)

        if not crops:
            return Image.new("RGB", (1, target_h), (255, 255, 255))

        gaps = [r.randint(*gap_px) for _ in range(len(crops) - 1)]
        total_w = sum(c.width for c in crops) + sum(gaps)
        out = Image.new("L", (total_w, target_h), 255)
        x = 0
        for i, c in enumerate(crops):
            out.paste(c, (x, 0))
            x += c.width
            if i < len(gaps):
                x += gaps[i]
        return out.convert("RGB")


# =============================================================================
# Text content generators (now Appen-pool-aware)
# =============================================================================

def _to_burmese_digits(s: str) -> str:
    return "".join(BURMESE_DIGIT_MAP.get(c, c) for c in s)


def _maybe_burmese(r: random.Random, s: str) -> str:
    """With probability BURMESE_DIGITS_PROB, convert Arabic digits to Burmese."""
    if r.random() < BURMESE_DIGITS_PROB:
        return _to_burmese_digits(s)
    return s


def gen_vendor_name(r: random.Random, pools: dict) -> str:
    patterns = [
        lambda: f"{r.choice(EN_BRANDS)} {r.choice(EN_SUFFIXES)}",
        lambda: f"{r.choice(EN_BRANDS)} {r.choice(EN_SUFFIXES)} {r.choice(['LTD', 'CO.', 'Online'])}",
        lambda: f"{r.choice(MY_NAME_PREFIXES)}{r.choice(MY_ITEMS)}",
        lambda: f"{r.choice(MY_NAME_PREFIXES)}{r.choice(MY_ITEMS)} {r.choice(MY_BUSINESS_CATS)}",
        lambda: r.choice(MY_BUSINESS_CATS),
    ]
    # Prefer appen-mined vendor names ~30% of the time
    if pools.get("vendors") and r.random() < 0.3:
        return r.choice(pools["vendors"])
    return r.choice(patterns)()


def gen_address(r: random.Random, pools: dict) -> str:
    num_style = r.choice([
        f"အမှတ် ({r.randint(1, 500)})",
        f"အမှတ် (_BURMESE_)",  # marker to replace with Burmese digits
    ])
    num_style = num_style.replace("_BURMESE_", _to_burmese_digits(str(r.randint(1, 500))))
    city = r.choice(pools.get("cities") or ["ရန်ကုန်"])
    parts = [num_style, r.choice(MY_STREET_WORDS), f"{city}မြို့"]
    r.shuffle(parts)
    return "၊ ".join(parts) + " ။"


def gen_phone(r: random.Random, pools: dict = None) -> str:
    styles = [
        lambda: f"09-{r.randint(100, 999)}{r.randint(100, 999)}{r.randint(100, 999)}",
        lambda: f"09 {r.randint(100, 999)} {r.randint(100, 999)} {r.randint(100, 999)}",
        lambda: f"09{r.randint(100000000, 999999999)}",
        lambda: f"02-{r.randint(1000000, 9999999)}",
        lambda: f"01-{r.randint(100000, 999999)}",
        lambda: f"09 - {r.randint(100, 999)} {r.randint(100, 999)} {r.randint(100, 999)}",
    ]
    return styles[r.randrange(len(styles))]()


def gen_phone_list(r: random.Random, pools: dict = None) -> str:
    """Multi-phone comma-separated line like '09-751000068,254484,09-751000058'."""
    n = r.randint(2, 4)
    phones = []
    for _ in range(n):
        if r.random() < 0.5:
            phones.append(f"09-{r.randint(100, 999)}{r.randint(100, 999)}{r.randint(100, 999)}")
        else:
            phones.append(f"{r.randint(100000, 999999)}")
    return ",".join(phones)


def gen_date(r: random.Random, pools: dict = None) -> str:
    day = r.randint(1, 28)
    month = r.randint(1, 12)
    year_full = r.randint(2018, 2024)
    year_short = year_full % 100
    styles = [
        lambda: f"{day}.{month}.{year_full}",
        lambda: f"{day}/{month}/{year_short}",
        lambda: f"{day:02d}.{month:02d}.{year_full}",
        lambda: f"{day}-{month}-{year_short}",
        lambda: f"Date: {day:02d}/{month:02d}/{year_full}",
        lambda: f"{day:02d}/{month:02d}/{year_full}",
    ]
    date_str = styles[r.randrange(len(styles))]()
    return _maybe_burmese(r, date_str)


def gen_price(r: random.Random, pools: dict = None) -> str:
    base = r.choice([500, 1000, 2000, 3000, 5000, 10000, 20000, 50000, 100000, 60000, 120000])
    multiplier = r.choice([1, 1, 1, 2, 3, 5])
    amount = base * multiplier
    styles = [
        lambda: f"{amount:,}",
        lambda: f"{amount}",
        lambda: f"K {amount:,}",
        lambda: f"K{amount:,}",
        lambda: f"{amount:,} Ks",
        lambda: f"- {amount:,}",
        lambda: f": {amount:,}",
    ]
    price_str = styles[r.randrange(len(styles))]()
    return _maybe_burmese(r, price_str)


def gen_item_line(r: random.Random, pools: dict) -> str:
    item = r.choice(MY_ITEMS)
    qty = r.choice([1, 1, 1, 2, 3, 5, 6, 10])
    units = pools.get("unit_words") or ["ကီလို"]
    unit = r.choice(["", "", r.choice(units + ["ပိဿာ", "ပိုင့်", "ပုလင်း", "ထုပ်"])])
    unit_price = r.choice([500, 1000, 2000, 5000, 10000, 20000])
    total = qty * unit_price
    # Appen-style format: "ITEM QTY+UNIT UNIT_PRICE TOTAL" (column-aligned with spaces)
    if unit:
        return f"{item} {qty}{unit} {unit_price:,} {total:,}"
    return f"{item} {qty} {unit_price:,} {total:,}"


def gen_label_value(r: random.Random, pools: dict) -> str:
    """Labeled field using real Appen-mined labels + separators."""
    label_pool = pools.get("labels_colon") or ["ဖုန်း", "လိပ်စာ", "အမည်"]
    label = r.choice(label_pool)
    sep_pool = pools.get("sep_variants") or [": ", " : "]
    sep = r.choice(sep_pool)

    # Value type based on label meaning (phone-y labels → phone, date-y → date, etc.)
    # Simplified: pick a random value style
    value_fn = r.choice([
        lambda: gen_price(r, pools),
        lambda: gen_date(r, pools),
        lambda: gen_phone(r, pools),
        lambda: r.choice(MY_PERSON_NAMES),
        lambda: f"{r.choice(['Mingaladon', 'Yangon', 'Mandalay'])}, {r.choice(pools.get('cities') or ['Yangon'])}",
    ])
    value = value_fn()
    return f"{label}{sep}{value}"


def gen_total_line(r: random.Random, pools: dict) -> str:
    """Totals line using Appen space-labels, with real separators."""
    label_pool = pools.get("labels_space") or ["ကျသင့်ငွေ", "စုစုပေါင်း"]
    label = r.choice(label_pool)
    value = gen_price(r, pools)
    # Space, dash, or colon separator
    sep = r.choice(["  ", " ", " - ", " : "])
    return f"{label}{sep}{value}"


def gen_voucher_line(r: random.Random, pools: dict) -> str:
    """Render Appen voucher_tmpls like 'Vou No : {CODE} Date:{DATE}'."""
    tmpl = r.choice(pools.get("voucher_tmpls") or ["Vou No : {CODE} Date:{DATE}"])
    code = f"{r.choice(['P', 'K', 'V', 'VN'])}{r.randint(10000, 99999999)}"
    return (tmpl
            .replace("{CODE}", code)
            .replace("{DATE}", gen_date(r, pools))
            .replace("{TIME}", f"{r.randint(1, 12):02d}:{r.randint(0, 59):02d}:{r.randint(0, 59):02d} PM"))


def gen_payment_line(r: random.Random, pools: dict) -> str:
    tmpl = r.choice(pools.get("payment_tmpls") or ["Payment : Cash Down Time:{TIME}"])
    return (tmpl
            .replace("{TIME}", f"{r.randint(1, 12):02d}:{r.randint(0, 59):02d}:{r.randint(0, 59):02d} PM"))


def gen_header_row(r: random.Random, pools: dict) -> str:
    return r.choice(pools.get("header_rows") or ["အမျိုးအမည် ဦးရေ", "ခု နှုန်း သင့်ငွေ"])


def gen_footer(r: random.Random, pools: dict) -> str:
    return r.choice(pools.get("footers") or ["ကျေးဇူးတင်ပါသည်။"])


def gen_customer_line(r: random.Random, pools: dict) -> str:
    name = r.choice(MY_PERSON_NAMES + ["Customer", "Guest"])
    return f"Customer: {name}"


# Field type → (weight, name, content_fn, default_handwritten)
FIELD_TYPES = [
    (5, "vendor_name",   gen_vendor_name,   False),
    (3, "address",       gen_address,       False),
    (3, "phone",         gen_phone,         False),
    (2, "phone_list",    gen_phone_list,    False),
    (5, "date",          gen_date,          True),
    (6, "item_line",     gen_item_line,     True),
    (4, "price",         gen_price,         True),
    (4, "total",         gen_total_line,    False),
    (6, "label_value",   gen_label_value,   True),
    (2, "voucher_line",  gen_voucher_line,  False),
    (2, "payment_line",  gen_payment_line,  False),
    (2, "header_row",    gen_header_row,    False),
    (2, "footer",        gen_footer,        False),
    (1, "customer",      gen_customer_line, False),
]


# =============================================================================
# Rendering
# =============================================================================

def _list_fonts(dir_path: Path) -> List[Path]:
    if not dir_path.exists():
        return []
    return sorted(list(dir_path.glob("*.ttf")) + list(dir_path.glob("*.otf")))


# --- HarfBuzz + FreeType complex-script renderer ---
# PIL's default text layout does not perform Myanmar text shaping (vowel
# reordering, consonant stacking, medial attachment, tone mark placement).
# Below we use uharfbuzz for shaping and freetype-py for glyph rasterization.
# This renders Burmese script correctly on all platforms including Windows,
# without requiring libraqm or system HarfBuzz installation.

try:
    import uharfbuzz as _hb
    import freetype as _ft
    _SHAPING_AVAILABLE = True
except Exception:
    _SHAPING_AVAILABLE = False


# Cache HarfBuzz + FreeType face objects per font path (expensive to create)
_SHAPING_CACHE: dict = {}


def _get_shaping_font(font_path: Path, font_size: int):
    """Load a font for HarfBuzz shaping + FreeType rasterization. Cached."""
    key = (str(font_path), font_size)
    if key in _SHAPING_CACHE:
        return _SHAPING_CACHE[key]

    # HarfBuzz font for shaping
    with open(font_path, "rb") as f:
        font_bytes = f.read()
    hb_blob = _hb.Blob(font_bytes)
    hb_face = _hb.Face(hb_blob)
    hb_font = _hb.Font(hb_face)
    hb_font.scale = (font_size * 64, font_size * 64)   # 26.6 fixed-point

    # FreeType face for rasterization
    ft_face = _ft.Face(str(font_path))
    ft_face.set_char_size(font_size * 64)

    _SHAPING_CACHE[key] = (hb_font, ft_face)
    return hb_font, ft_face


def _shape_and_rasterize(text: str, font_path: Path, font_size: int,
                          ink_color: Tuple[int, int, int],
                          bg_color: Tuple[int, int, int],
                          padding: int) -> Image.Image:
    """Shape text with HarfBuzz, rasterize with FreeType, composite to PIL."""
    hb_font, ft_face = _get_shaping_font(font_path, font_size)

    # 1. Shape the text — HarfBuzz handles Myanmar reordering + stacking
    buf = _hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    _hb.shape(hb_font, buf)
    infos = buf.glyph_infos
    positions = buf.glyph_positions

    if not infos:
        return Image.new("RGB", (max(1, 2 * padding),
                                  max(1, font_size + 2 * padding)), bg_color)

    # 2. First pass: load each glyph and IMMEDIATELY COPY the bitmap data.
    # CRITICAL: FreeType reuses the same internal buffer on every load_glyph
    # call, so we cannot store references — we must copy the pixel data
    # out into our own numpy arrays before loading the next glyph.
    glyphs = []
    pen_x = 0.0
    x_min = y_min = float("inf")
    x_max = y_max = float("-inf")

    for info, pos in zip(infos, positions):
        gid = info.codepoint                     # glyph INDEX after shaping
        ft_face.load_glyph(gid, _ft.FT_LOAD_RENDER)
        bitmap = ft_face.glyph.bitmap
        bw = bitmap.width
        bh = bitmap.rows
        pitch = abs(bitmap.pitch)
        bl = ft_face.glyph.bitmap_left
        bt = ft_face.glyph.bitmap_top

        # COPY the bitmap pixel data NOW (before the next load_glyph wipes it)
        arr = None
        if bw > 0 and bh > 0 and len(bitmap.buffer) > 0:
            raw = np.array(bitmap.buffer, dtype=np.uint8)
            if pitch >= bw:
                arr = raw.reshape((bh, pitch))[:, :bw].copy()
            else:
                arr = raw.reshape((bh, bw)).copy()

        x_off = pos.x_offset / 64.0
        y_off = pos.y_offset / 64.0
        x_adv = pos.x_advance / 64.0

        # Glyph top-left in image coordinates (baseline at y = 0, up is negative)
        gx = pen_x + x_off + bl
        gy = -bt - y_off

        glyphs.append({"arr": arr, "x": gx, "y": gy, "w": bw, "h": bh})

        if arr is not None:
            x_min = min(x_min, gx)
            x_max = max(x_max, gx + bw)
            y_min = min(y_min, gy)
            y_max = max(y_max, gy + bh)

        pen_x += x_adv

    # Handle degenerate case — no visible glyphs
    if x_max <= x_min or y_max <= y_min:
        W = max(1, int(pen_x) + 2 * padding)
        H = max(1, font_size + 2 * padding)
        return Image.new("RGB", (W, H), bg_color)

    # 3. Allocate PIL image sized to the shaped bounding box + padding
    W = int(x_max - x_min) + 2 * padding
    H = int(y_max - y_min) + 2 * padding
    img = Image.new("RGB", (max(1, W), max(1, H)), bg_color)

    # 4. Composite each glyph at its shaped position
    for g in glyphs:
        arr = g["arr"]
        if arr is None:
            continue
        bh_, bw_ = arr.shape
        glyph_rgb = np.full((bh_, bw_, 3), ink_color, dtype=np.uint8)
        glyph_pil = Image.fromarray(glyph_rgb, mode="RGB")
        alpha = Image.fromarray(arr, mode="L")
        dx = int(g["x"] - x_min) + padding
        dy = int(g["y"] - y_min) + padding
        img.paste(glyph_pil, (dx, dy), mask=alpha)

    return img


def render_text_line(text: str, font_path: Path, font_size: int = 28,
                      ink_color: Tuple[int, int, int] = (0, 0, 0),
                      bg_color: Tuple[int, int, int] = (255, 255, 255),
                      padding: int = 8) -> Image.Image:
    """Render text to a tightly cropped RGB image.

    Uses HarfBuzz (via uharfbuzz) for Myanmar complex text shaping with
    FreeType (via freetype-py) for glyph rasterization. This produces
    visually correct Burmese output with proper vowel reordering,
    consonant stacking, medial attachment, and tone mark placement.

    Falls back to PIL's basic text drawing if uharfbuzz/freetype-py aren't
    installed — that fallback does NOT shape Myanmar correctly.
    """
    if _SHAPING_AVAILABLE:
        try:
            return _shape_and_rasterize(
                text, font_path, font_size, ink_color, bg_color, padding,
            )
        except Exception as e:
            # Fall through to PIL fallback if shaping fails for any reason
            import sys
            print(f"[warn] HarfBuzz shaping failed ({e}), using PIL fallback", file=sys.stderr)

    # Fallback: original PIL renderer (does NOT shape Myanmar correctly)
    font = ImageFont.truetype(str(font_path), font_size)
    dummy = Image.new("RGB", (1, 1), bg_color)
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    W = text_w + 2 * padding
    H = text_h + 2 * padding
    img = Image.new("RGB", (W, H), bg_color)
    draw = ImageDraw.Draw(img)
    draw.text((padding - bbox[0], padding - bbox[1]), text, fill=ink_color, font=font)
    return img


def render_mixed_line(text: str, font_path: Path, glyph_bank: Optional[GlyphBank],
                       r: random.Random, font_size: int = 28,
                       ink_color: Tuple[int, int, int] = (0, 0, 0),
                       bg_color: Tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Render a text line where Burmese digits use the glyph bank
    (if available) and the rest uses PIL+TTF. Segments are concatenated
    horizontally with light spacing.
    """
    if glyph_bank is None or not glyph_bank.available:
        return render_text_line(text, font_path, font_size, ink_color, bg_color)

    # Split into runs of (is_glyph, substring)
    runs: List[Tuple[bool, str]] = []
    cur = ""
    cur_is_glyph = False
    for ch in text:
        this_is_glyph = ch in BURMESE_DIGITS or ch == "."
        if this_is_glyph == cur_is_glyph and cur:
            cur += ch
        else:
            if cur:
                runs.append((cur_is_glyph, cur))
            cur = ch
            cur_is_glyph = this_is_glyph
    if cur:
        runs.append((cur_is_glyph, cur))

    # Decide: use glyphs only if the glyph-portion is non-trivial AND renderable
    glyph_text_total = "".join(s for is_g, s in runs if is_g)
    if not glyph_text_total or not glyph_bank.can_render(glyph_text_total):
        return render_text_line(text, font_path, font_size, ink_color, bg_color)

    # Render each run
    pieces = []
    target_h = int(font_size * 1.1)
    for is_glyph, sub in runs:
        if is_glyph:
            pieces.append(glyph_bank.render(sub, r, target_h=target_h))
        else:
            pieces.append(render_text_line(sub, font_path, font_size,
                                            ink_color, bg_color, padding=2))

    # Concatenate horizontally, pad heights to match
    max_h = max(p.height for p in pieces)
    total_w = sum(p.width for p in pieces) + 4 * (len(pieces) - 1)
    out = Image.new("RGB", (total_w, max_h + 8), bg_color)
    x = 4
    for p in pieces:
        y = (max_h - p.height) // 2 + 4
        out.paste(p, (x, y))
        x += p.width + 4
    return out


def apply_degradation(img: Image.Image, r: random.Random,
                       is_handwritten: bool = False) -> Image.Image:
    arr = np.array(img).astype(np.float32)

    if r.random() < 0.5:
        tint = np.array([r.randint(240, 255), r.randint(235, 250),
                         r.randint(225, 245)], dtype=np.float32)
        mask = (arr.mean(axis=-1) > 200).astype(np.float32)[..., None]
        arr = arr * (1 - 0.3 * mask) + tint * 0.3 * mask

    noise_scale = r.uniform(3, 10) if is_handwritten else r.uniform(2, 6)
    arr += np.random.normal(0, noise_scale, arr.shape)

    if r.random() < 0.3:
        H = arr.shape[0]
        fade = np.linspace(1.0, r.uniform(0.75, 0.95), H)
        if r.random() < 0.5:
            fade = fade[::-1]
        arr = arr * fade[:, None, None]

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr)

    if r.random() < 0.3:
        out = out.filter(ImageFilter.GaussianBlur(radius=r.uniform(0.3, 0.8)))

    if r.random() < 0.6:
        max_angle = 3 if is_handwritten else 1.5
        out = out.rotate(r.uniform(-max_angle, max_angle),
                         resample=Image.Resampling.BILINEAR,
                         fillcolor=(255, 255, 255), expand=False)

    if r.random() < 0.2:
        arr2 = np.array(out).astype(np.float32)
        for _ in range(r.randint(2, 8)):
            x = r.randint(0, arr2.shape[1] - 1)
            y = r.randint(0, arr2.shape[0] - 1)
            sz = r.randint(1, 3)
            val = r.randint(20, 80) if r.random() < 0.5 else r.randint(220, 255)
            arr2[max(0, y - sz):y + sz, max(0, x - sz):x + sz] = val
        out = Image.fromarray(np.clip(arr2, 0, 255).astype(np.uint8))

    return out


def finalize_to_crnn_input(img: Image.Image) -> Image.Image:
    img = img.convert("L")
    w, h = img.size
    scale = IMG_HEIGHT / h
    new_w = max(IMG_MIN_WIDTH, min(IMG_MAX_WIDTH, int(round(w * scale))))
    return img.resize((new_w, IMG_HEIGHT), Image.Resampling.LANCZOS)


# =============================================================================
# Main generator
# =============================================================================

class SyntheticReceiptGenerator:
    def __init__(self,
                 printed_fonts_dir: Path = PRINTED_FONT_DIR,
                 handwritten_fonts_dir: Path = HANDWRITTEN_FONT_DIR,
                 glyph_bank_dir: Optional[Path] = None,
                 seed: Optional[int] = None):
        self.r = random.Random(seed)
        self.printed_fonts = _list_fonts(printed_fonts_dir)
        self.handwritten_fonts = _list_fonts(handwritten_fonts_dir)
        self.glyph_bank = GlyphBank(glyph_bank_dir) if glyph_bank_dir else None
        self.pools = mine_pools()
        self._check_fonts()
        print(f"[appen] pools: " + ", ".join(
            f"{k}={len(v)}" for k, v in self.pools.items() if isinstance(v, list)))

    def _check_fonts(self) -> None:
        if not self.printed_fonts:
            raise RuntimeError(
                f"No printed fonts in {PRINTED_FONT_DIR}. "
                "Run download_fonts.py or manually add .ttf files there."
            )
        print(f"[fonts] printed:     {len(self.printed_fonts)} files")
        if not self.handwritten_fonts:
            print(f"[fonts] handwritten: 0 files (using printed with heavier distortion)")
            self.handwritten_fonts = list(self.printed_fonts)
        else:
            print(f"[fonts] handwritten: {len(self.handwritten_fonts)} files")

    def _pick_field_type(self):
        weights = [w for (w, _, _, _) in FIELD_TYPES]
        choice = self.r.choices(range(len(FIELD_TYPES)), weights=weights, k=1)[0]
        _, name, fn, default_hw = FIELD_TYPES[choice]
        return name, fn, default_hw

    def generate_one(self) -> Tuple[Image.Image, str, dict]:
        ftype, content_fn, default_hw = self._pick_field_type()

        base = HANDWRITTEN_PROB if default_hw else (1 - HANDWRITTEN_PROB)
        is_hw = self.r.random() < base

        text = content_fn(self.r, self.pools)
        text = unicodedata.normalize("NFC", text)

        font_pool = self.handwritten_fonts if is_hw else self.printed_fonts
        font_path = self.r.choice(font_pool)
        font_size = self.r.randint(24, 34)

        ink_color = (0, 0, 0)
        if is_hw and self.r.random() < 0.6:
            ink_color = (self.r.randint(0, 40), self.r.randint(0, 60),
                         self.r.randint(80, 200))

        # Use glyph bank for Burmese digits when handwritten mode is on
        use_glyphs = is_hw and self.glyph_bank and self.glyph_bank.available
        if use_glyphs:
            img = render_mixed_line(text, font_path, self.glyph_bank, self.r,
                                     font_size=font_size, ink_color=ink_color)
        else:
            img = render_text_line(text, font_path, font_size=font_size,
                                    ink_color=ink_color)

        img = apply_degradation(img, self.r, is_handwritten=is_hw)
        img = finalize_to_crnn_input(img)

        meta = {"field_type": ftype, "handwritten": is_hw,
                "font": font_path.name, "glyph_bank_used": use_glyphs, "text": text}
        return img, text, meta

    def generate_batch(self, count: int, out_dir: Path,
                       index_file: str = "index.json") -> None:
        out_dir = Path(out_dir)
        img_dir = out_dir / "img"
        img_dir.mkdir(parents=True, exist_ok=True)

        entries = []
        for i in range(count):
            img, text, meta = self.generate_one()
            fname = f"{i+1:07d}.png"
            img.save(img_dir / fname)
            entries.append({"filename": fname, "text": text, "meta": meta})
            if (i + 1) % 500 == 0:
                print(f"  generated {i+1}/{count}")

        with (out_dir / index_file).open("w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)
        print(f"Done. Wrote {count} samples to {out_dir}")


# =============================================================================
# CLI
# =============================================================================

def _demo(gen: SyntheticReceiptGenerator, count: int, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Demo: generating {count} samples to {out_dir}/ ===")
    for i in range(count):
        img, text, meta = gen.generate_one()
        fname = f"demo_{i+1:02d}.png"
        img.save(out_dir / fname)
        tags = []
        tags.append("[HW]" if meta["handwritten"] else "[PR]")
        if meta["glyph_bank_used"]:
            tags.append("[GLYPH]")
        tagstr = "".join(tags)
        print(f"  {fname}  {tagstr}  field={meta['field_type']:14s}  text={text[:70]!r}")
    print(f"\nOpen {out_dir}/ to inspect.")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--generate", action="store_true")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--out", type=str, default="./synthetic_demo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--printed-fonts-dir", type=str, default=str(PRINTED_FONT_DIR))
    parser.add_argument("--handwritten-fonts-dir", type=str, default=str(HANDWRITTEN_FONT_DIR))
    parser.add_argument("--glyph-bank", type=str, default=None,
                        help="Path to NRC glyph bank (from nrc_glyph_extract.py)")
    args = parser.parse_args()

    gen = SyntheticReceiptGenerator(
        printed_fonts_dir=Path(args.printed_fonts_dir),
        handwritten_fonts_dir=Path(args.handwritten_fonts_dir),
        glyph_bank_dir=Path(args.glyph_bank) if args.glyph_bank else None,
        seed=args.seed,
    )

    out = Path(args.out)
    if args.demo:
        _demo(gen, args.count, out)
    else:
        print(f"Generating {args.count} training samples to {out}/")
        gen.generate_batch(args.count, out)


if __name__ == "__main__":
    main()
