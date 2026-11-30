# Demo quick-start

One-command inference demo for the yayshay Burmese receipt OCR model.
Downloads the pretrained weights from HuggingFace Hub on first run, then
runs greedy CTC and LM-fusion inference on sample receipt lines.

## Setup

```bash
# Clone the repo
git clone https://github.com/HanThitNyiNyi/burmeseocr
cd burmeseocr

# Install deps
pip install -r requirements.txt
```

## Run on built-in samples (Appen receipt + NRC date)

The default demo runs on two built-in samples showing both the receipt
and handwritten-date domains, and saves visualization PNGs to
`demo_output/`:

```bash
python scripts/demo.py
```

What happens:

1. Downloads `crnn_best.pt` (~95 MB) and `char_lm_4gram.json` (~1 MB) from
   https://huggingface.co/ethanhan12/burmese_receipt_ocr_yayshay
2. Caches them locally in `./hf_cache/` (future runs skip the download)
3. **Receipt sample**: loads 1 Appen train line crop, transcribes it with
   greedy CTC and LM fusion, saves `demo_output/sample_appen_receipt.png`
   showing the input image above both predictions and the ground truth
4. **NRC sample**: downloads 1 NRC handwritten-date image from HuggingFace,
   transcribes it the same way, saves `demo_output/sample_nrc_date.png`
   (requires `HF_TOKEN` env var and dataset-terms agreement — skip with
   `--no-nrc` if not set up)
5. Prints text predictions + edit distances to stdout

Each visualization PNG shows the exact input image at the top and the
truth + greedy + LM-fusion predictions below, so you can read Burmese
output without needing a Myanmar-capable terminal font.

Expected output:

```
yayshay Burmese receipt OCR — inference demo
================================================================
Downloading model from HF repo: ethanhan12/burmese_receipt_ocr_yayshay
  CRNN: ./hf_cache/crnn_best.pt
  LM:   ./hf_cache/char_lm_4gram.json

Loading model into memory...
  CRNN loaded  (use_stn=False, 8.27M params)
  LM loaded    (n=4, 20905 contexts)

=== Appen receipt line (sample 0) ===
  Truth    : 'မန္တလေး : 02-4034045.4080397,09-751000064,751000035'
  Greedy   : 'မန္တလေး : 02-4034045.4080397,09-751000064,751000035'  (edits=0)
  LM fused : 'မန္တလေး : 02-4034045.4080397,09-751000064,751000035'  (edits=0)
  Saved visualization: demo_output/sample_appen_receipt.png

=== NRC handwritten date (sample 0) ===
  Truth    : '၃.၆.၁၉၉၅'
  Greedy   : '၃.၆.၁၉၉၅'  (edits=0)
  LM fused : '၃.၆.၁၉၉၅'  (edits=0)
  Saved visualization: demo_output/sample_nrc_date.png

Done.
Visualizations saved in: /path/to/demo_output
```

Open the PNGs in any image viewer to see the actual input receipt line
and the handwritten date, each with the model's predictions below.

### Skip NRC (don't want to agree to dataset terms)

```bash
python scripts/demo.py --no-nrc
```

Runs only the Appen receipt example. Faster + no HF token needed.

### Try different sample indices

```bash
# Different receipt line and different NRC date
python scripts/demo.py --appen-sample-idx 10 --nrc-sample-idx 500
```

## Run on your own image

```bash
python scripts/demo.py --image path/to/your_receipt_line.png
```

Requirements:
- Image should be a single text line (not a whole receipt)
- Height can be any — the script resizes to 32px
- Width: variable (recommended 48-1024 px)
- Format: any format OpenCV can read (PNG, JPG, TIFF, BMP, etc.)

## Options

```
--hf-repo REPO           Pull weights from a different HF repo
                         Default: ethanhan12/burmese_receipt_ocr_yayshay
                         Useful if you've fine-tuned the model and uploaded
                         your own variant.

--cache-dir DIR          Where to cache HF-downloaded files
                         Default: ./hf_cache

--out-dir DIR            Where to save visualization PNGs
                         Default: ./demo_output

--image PATH             Transcribe a single image file + save a PNG with
                         its prediction. If omitted, runs on built-in
                         Appen + NRC samples.

--appen-sample-idx N     Which Appen train sample to use (default: 0)
                         Range: 0 to 41 (42 samples total).

--nrc-sample-idx N       Which NRC sample to use (default: 0)
                         Range: 0 to 9660.

--no-nrc                 Skip the NRC sample. Useful if you haven't
                         accepted the gated dataset's terms.

--alpha FLOAT            LM fusion mixing weight (default: 0.2)
                         Lower (0.1-0.2) = more visual trust
                         Higher (0.3+) = more linguistic trust
                         Our paper found 0.2 optimal for Appen receipts.

--beam-width N           CTC beam search width (default: 20)
                         Larger = slower but potentially more accurate.

--device cpu|cuda        Where to run inference (default: cpu)
                         CPU is fine for single-image inference (~1 sec).
                         GPU helps for large batch jobs.
```

## Cropping a line from a full receipt

If you have a full receipt photo and want to try the demo on it,
you'll need to crop a single text line first. Options:

- Manually in any image editor (Preview, Photoshop, GIMP)
- Programmatically via a text detection model (e.g. CRAFT, DBNet)
- Use the LabelMe JSON approach we use for Appen receipts
  (see `scripts/ocr_data.py::AppenLineDataset` for the pattern)

For prototype use, manually cropping in Preview takes 10 seconds.

## Expected inference speed

| Hardware | Single line (greedy) | Single line (LM fusion) |
|---|---|---|
| CPU (modern laptop) | ~50 ms | ~500 ms |
| GPU (RTX 3090 or similar) | ~5 ms | ~100 ms |

LM fusion is slower because it runs prefix beam search in pure Python.
For batch jobs, consider calling `evaluate_model(...)` directly from
`evaluate.py` which batches images efficiently.

## Troubleshooting

### "Could not find char_lm_4gram.json"

Your HF repo may have uploaded the file as `char_lm_4gram_v5.json` instead
of `char_lm_4gram.json`. The demo tries both. If neither works:

```bash
# Check what's actually in your HF repo
python -c "
from huggingface_hub import list_repo_files
for f in list_repo_files('ethanhan12/burmese_receipt_ocr_yayshay'):
    print(f)
"
```

### "Could not load Appen data"

You're running the demo from the wrong directory. `cd` into the repo root
first:

```bash
cd yayshay   # or wherever you cloned it
python scripts/demo.py
```

The demo expects `01_appen_bills/` to be at `../01_appen_bills/` relative
to `scripts/demo.py`.

### Burmese text looks like gibberish in the terminal

Terminal rendering issue — not your model. Myanmar script uses combining
diacritics and visual-vs-logical reordering that most monospace terminal
fonts can't handle. View the output logs in Jupyter, VSCode (with Noto
Sans Myanmar), or a browser.
