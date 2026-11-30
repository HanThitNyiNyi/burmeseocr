# Synthetic Burmese Receipts — generation guide

Produces line-level training images that match real Myanmar receipt
distribution: short printed headers, handwritten dates/amounts/item names,
label-value pairs, totals rows, etc.

Target impact: closes the "receipt domain" gap that BHSD alone couldn't.
Expected improvement after retraining with synthetic receipts: Appen CER
from ~20% → ~10–12%.

---

## How to use

### 1. Install Pillow if not already

```bash
pip install Pillow
```

### 2. Add fonts

Create two folders and drop TTF/OTF font files into them:

```
yayshay_dataset/scripts/
├── fonts/
│   ├── printed/         # Regular Myanmar Unicode fonts
│   │   ├── NotoSansMyanmar-Regular.ttf
│   │   ├── Padauk-Regular.ttf
│   │   └── Pyidaungsu-Regular.ttf
│   └── handwritten/     # Burmese handwriting-style fonts
│       ├── Masterpiece-SpringRevolution.ttf
│       ├── BurmeseHandwritingStyle04.ttf
│       └── ... (whatever you can find)
```

#### Printed fonts — all free

- **Noto Sans Myanmar**: https://fonts.google.com/noto/specimen/Noto+Sans+Myanmar
- **Padauk**: https://software.sil.org/padauk/
- **Pyidaungsu**: Common Myanmar system font, widely distributed

#### Handwritten fonts — harder to source

Free options (may need some digging):
- **Masterpiece Spring Revolution** — often distributed from Myanmar font
  collections on GitHub or cultural-heritage sites
- **Myanmar Chatulight**, **Myanmar Phiskel**, **Myanmar Sanpya** — some of
  these look hand-written
- **"Burmese Handwriting Style" series** — mentioned in the myOCR paper;
  check GitHub repos of Myanmar NLP groups

Even 2–3 handwriting-style fonts are enough for diversity — the renderer
adds blue ink color, random size, slight rotation, and texture degradation
on top.

### 3. Verify with demo mode

Generate 10 demo samples, visually confirm they look right:

```bash
cd yayshay_dataset/scripts
python synthetic_receipts.py --demo --count 10 --out ./synthetic_demo
```

Then open the `./synthetic_demo/` folder and look at `demo_01.png` through
`demo_10.png`. Check:

- ✅ Printed lines look like real printed receipts
- ✅ Handwritten lines look hand-drawn (blue ink is OK)
- ✅ Text is readable (if blurry or garbled, your font files may be broken)
- ✅ Content is varied (not all identical)

### 4. Generate the full training set

```bash
python synthetic_receipts.py --generate --count 30000 --out /workspace/synthetic_receipts
```

Takes ~15 minutes on CPU. Output:
```
/workspace/synthetic_receipts/
├── img/
│   ├── 0000001.png  (and 29,999 more)
│   └── ...
└── index.json       # filename + text label for every image
```

### 5. Use in training

The generator writes to a `SyntheticReceiptsDataset` compatible format. To
use it in `train.py`, we would add a new mode that mixes alex + BHSD +
synthetic. Something like:

```python
from datasets import SyntheticReceiptsDataset

synth = SyntheticReceiptsDataset(
    root="/workspace/synthetic_receipts",
    apply_otsu=True,
    augment=True,
)
```

We can wire this into `make_mixed_training_set()` as a third stream with its
own weight (e.g. 40% printed / 20% BHSD / 40% synthetic), or add a new
`--mode synth` / `--mode all` option.

---

## Design choices

### Field-type distribution

Hand-counted from the 5 Appen receipts:

| Field type | Weight | Default handwritten? |
|---|---|---|
| Vendor name | 5 | printed |
| Address | 4 | printed |
| Phone number | 4 | printed |
| Date | 6 | **handwritten** |
| Item line | 8 | **handwritten** |
| Price | 5 | **handwritten** |
| Total row | 4 | printed |
| Label-value row | 5 | **handwritten** |

Overall: ~60% handwritten, ~40% printed — matches our receipt observations.

### Rendering strategy

**Printed lines:**
- Pick random font from `fonts/printed/`
- Black ink
- Font size 24–34
- Mild degradation (small rotation, light noise)

**Handwritten lines:**
- Pick random font from `fonts/handwritten/`
- Blue ink 60% of the time, black 40%
- Font size 24–34
- Heavier degradation (more rotation, more noise, occasional crumple
  speckles)

Both go through:
- Random paper tint
- Gaussian noise
- Occasional thermal fade gradient
- Light Gaussian blur
- Small rotation (±3° handwritten, ±1.5° printed)
- Random ink specks / light patches (crumple simulation)

### Final output format

- Grayscale
- 32px tall (matches CRNN input)
- Width preserved by aspect ratio, clamped to [48, 800]

---

## Content pools — what the generator knows

Lives in `synthetic_receipts.py`, variables:

- **EN_BRANDS** — 29 English-style brand prefixes (SNOW, KSK, SHWE, ...)
- **EN_SUFFIXES** — 16 English suffixes (EXPRESS, SHOP, TRADING, ...)
- **MY_NAME_PREFIXES** — 13 Burmese business name prefixes (ရွှေ, ငွေ, ...)
- **MY_BUSINESS_CATS** — 10 business category phrases
- **MY_ITEMS** — 28 common items (foods, goods)
- **MY_CITIES** — 15 Myanmar cities
- **MY_STREET_WORDS** — 9 street/address components
- **MY_LABELS_PRINTED** — 23 form-field labels
- **MY_FOOTER_PHRASES** — 4 thank-you phrases

**To expand realism, add more to these lists in `synthetic_receipts.py`.**
E.g. if you want more items, append your own foods/goods to `MY_ITEMS`.

---

## Known limitations

1. **TTF handwriting fonts aren't as good as real human handwriting.** Real
   pen strokes vary per-character; TTFs are uniform. For truly realistic
   handwriting, we'd need to composite from BHSD sentence images (Option B
   from the design chat). Current approach is Option A only.

2. **Receipt layout is per-line, not per-receipt.** We generate single lines
   without inter-line layout structure. That's fine for the CRNN which
   reads one line at a time anyway, but doesn't capture receipt-level
   context.

3. **Content pools are small.** 28 items, 15 cities, 13 name prefixes.
   Training on 30K samples = each entry appears ~1000 times on average.
   Expand the pools for more realism.

4. **No price-realism model.** We randomly combine base × multiplier but
   there's no sense of "a plastic cup costs 500K, a kilo of rice costs
   2000K." Could be improved with Claude-generated item-price pairs.

5. **No real currency formatting diversity.** Real receipts use commas
   inconsistently and sometimes drop separators. We cover a few formats but
   not all.

---

## Extending further

Next steps that would improve the generator (not urgent):

- **Add more Burmese items** by scraping common Myanmar food/retail
  terminology or asking Claude to generate 200 more items
- **Composite handwritten characters** from our handwritten_chars folder
  when the handwriting font pool is small
- **Use BHSD sentences as handwritten item names** for very realistic
  handwriting style (Option B from the design chat)
- **Add thermal-printer font rendering** — overdraw at low DPI with dot-
  matrix style degradation
- **Full receipt synthesis** — stack multiple lines into a receipt layout
  before line-detecting them back out (teaches the model line-detection-
  aware context)
