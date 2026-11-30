# yayshay — Burmese Receipt OCR

End-to-end OCR for Myanmar (Burmese) handwritten/printed receipt line images.
CRNN + CTC + 4-gram LM shallow fusion. Trained on a 5-way balanced mix of
printed documents, handwritten sentences, handwritten dates, and
template-mined synthetic receipts.

## Results

| Dataset | Content | CER |
|---|---|---|
| **Appen receipts** (held-out test) | Hybrid printed + handwritten receipts | **19.40%** |
| **myOCR val** | Printed Burmese (books, press) | 0.97% |
| **alex val** | Printed Burmese (NUG government docs) | 2.38% |
| **BHSD val** | Handwritten Burmese sentences | 21.75% |

See [ARCHITECTURE.md](scripts/ARCHITECTURE.md) for pipeline details,
CTC math, LM fusion math, and the full ablation (including three
documented failure modes with autoregressive decoders).

## Try the demo in 30 seconds

```bash
git clone https://github.com/HanThitNyiNyi/burmeseocr
cd burmeseocr
pip install -r requirements.txt
python scripts/demo.py
```

This downloads the pretrained model from HuggingFace Hub and runs
inference on **two sample images**:

- **Appen receipt line** (hybrid printed + handwritten)
- **NRC handwritten date** (pure handwritten Burmese digits)

Saves PNG visualizations in `demo_output/` showing each input image above
its greedy and LM-fusion predictions + ground truth. No need for a
Myanmar-capable terminal font to inspect the results.

See [scripts/DEMO.md](scripts/DEMO.md) for `--image path.png` to run on
your own receipt line, `--no-nrc` to skip the NRC example, and all other
options.

## Why CRNN?

For Burmese OCR in 2025, CRNN + CTC + LM shallow fusion is the right
baseline, not a legacy choice. Short version:

- **No Burmese-pretrained transformer encoder exists** (TrOCR, Donut, etc.
  were pretrained on English/Chinese/Latin-script only)
- **50K training samples is in CRNN's sweet spot** but far below what
  from-scratch transformers need
- **CTC cannot hallucinate** — we empirically confirmed this by trying
  three autoregressive alternatives (VG-LC, char/syllable Post-OCR S2S),
  all of which generated fluent-but-wrong Burmese
- **Industry OCR systems converge on CRNN** for low-resource scripts
  (PaddleOCR, Tesseract 4+, EasyOCR)

Full discussion in [scripts/ARCHITECTURE.md § 0](scripts/ARCHITECTURE.md#0-why-crnn-and-not-a-more-recent-architecture).

## Quick start

### Option A — HuggingFace Hub (recommended)

```python
from huggingface_hub import hf_hub_download
import torch
from ocr_data import Vocab
from model import CRNN
from ctc_lm_decode import CharNGramLM, ctc_beam_search_with_lm
from PIL import Image
import numpy as np, cv2

# Download weights + LM once
ckpt_path = hf_hub_download("YOUR_HF_USERNAME/yayshay-burmese-ocr", "crnn_best.pt")
lm_path   = hf_hub_download("YOUR_HF_USERNAME/yayshay-burmese-ocr", "char_lm_4gram.json")

# Load model
vocab = Vocab()
model = CRNN(vocab_size=vocab.size, use_stn=False)
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model_state"])
model.eval()

# Load LM
lm = CharNGramLM.load(lm_path)

# Infer on an image
img = np.array(Image.open("receipt_line.png").convert("L"))
img = cv2.resize(img, (max(48, img.shape[1] * 32 // img.shape[0]), 32))
img_t = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0) / 255.0
log_probs = model(img_t)[:, 0, :]   # (T, V)

text = ctc_beam_search_with_lm(log_probs, vocab, lm=lm,
                               beam_width=20, alpha=0.2,
                               blank_idx=vocab.blank_idx)
print(text)
```

### Option B — clone the repo

```bash
git clone https://github.com/HanThitNyiNyi/burmeseocr
cd burmeseocr
pip install -r requirements.txt
python scripts/evaluate.py --checkpoint models/crnn_best.pt \
    --lm-path models/char_lm_4gram.json --lm-alpha 0.2 --beam-width 20 \
    --split appen_test --device cuda
```

## Project layout

```
yayshay/
├── README.md              (this file)
├── requirements.txt
├── scripts/
│   ├── ARCHITECTURE.md    Detailed pipeline + math documentation
│   ├── model.py           CRNN architecture (8.3M params)
│   ├── ocr_data.py        Datasets, Vocab, preprocessing
│   ├── ctc_lm_decode.py   CTC beam search + LM shallow fusion
│   ├── train.py           Training entrypoint
│   ├── evaluate.py        CLI evaluation with greedy / LM / Post-OCR
│   ├── synthetic_receipts.py    Template-mined synthetic generator
│   ├── appen_templates.py Template miner from APPEN_TRAIN_SET
│   ├── nrc_glyph_extract.py     Handwritten Burmese digit glyph bank
│   └── build_char_lm.py   Build the 4-gram LM from training labels
├── 01_appen_bills/        Appen Myanmar receipts (5 cards, labels only)
├── 02_printed_docs/       Printed Burmese docs (alexbeatson, 9,065 lines)
├── 05_handwritten_sentences/   BHSD (DatarrX, 2,249 lines)
└── models/
    └── crnn_best.pt       Production checkpoint (not in git — download from HF)
```

## Train from scratch

See `scripts/ARCHITECTURE.md` section 4 for the full training data mix.

```bash
# 1. Build the NRC glyph bank (requires HF_TOKEN; dataset is gated)
export HF_TOKEN="hf_..."
python scripts/nrc_glyph_extract.py --out /tmp/glyph_bank

# 2. Generate 30K synthetic receipts (uses APPEN_TRAIN_SET templates +
#    real handwritten Burmese digits from the glyph bank)
python scripts/synthetic_receipts.py --generate --count 30000 \
    --out /tmp/synthetic_receipts \
    --glyph-bank /tmp/glyph_bank

# 3. Train CRNN (equal 5-way mix, ~3.5 hr on an RTX 5070 Ti)
python scripts/train.py --mode mixed --epochs 40 --batch-size 32 --device cuda \
    --printed-mix-weight 0.5 \
    --synthetic-root /tmp/synthetic_receipts \
    --synthetic-mix-weight 0.20 \
    --nrc-mix-weight 0.20 \
    --myocr-mix-weight 0.20

# 4. Build the 4-gram LM from all training labels
python scripts/build_char_lm.py --n 4 \
    --include-nrc \
    --synthetic-index /tmp/synthetic_receipts/index.json \
    --out models/char_lm_4gram.json

# 5. Evaluate
python scripts/evaluate.py \
    --checkpoint models/checkpoints/crnn_best.pt \
    --lm-path models/char_lm_4gram.json --lm-alpha 0.2 --beam-width 20 \
    --split appen_test --device cuda
```

Total training cost: ~$0.75 on a Vast.ai RTX 5070 Ti.

## Data sources (public, cite if you use them)

| Source | License | Content |
|---|---|---|
| `alexbeatson/burmese_ocr_data` | Public Domain | 9,065 printed Burmese government-doc lines |
| `DatarrX/Burmese-Handwritten-Sentence-Dataset` | CC-BY | 2,249 handwritten sentences from 64 writers |
| `PyaeLinn/myNRC-OCR_Sample-Dataset` | Apache 2.0 (gated) | 9,661 handwritten Burmese date strips from NRC cards |
| `chuuhtetnaing/myOCR` | CC-BY-NC-SA-4.0 | 23,856 printed Burmese from books/press (preprocessed fork of LULab/myOCR) |
| Appen `IMG_OCR_MYA_CN/BILLS` | Kaggle research | 5 Myanmar receipt cards (local labels) |

## What didn't work (documented for reproducibility)

Three autoregressive decoder-based approaches were tried and all
hallucinated on heterogeneous low-resource training data:

- **VG-LC** (32M-param transformer decoder over CRNN lattice): 59% Appen CER
- **Post-OCR char-level Transformer-S2S** (1.9M params): 77% Appen CER
- **Post-OCR syllable-level Transformer-S2S** (2.8M params, sylbreak): 200%+ Appen CER

Code for all three is in `scripts/` (prefixed `vg_lc_*`, `post_ocr_*`) for
reproducibility. See `scripts/ARCHITECTURE.md` section 6.3.

## Citations

Core architecture:
- Shi, Bai, Yao 2017 — CRNN for scene text recognition (TPAMI)
- Graves et al. 2006 — Connectionist Temporal Classification (ICML)
- Hannun et al. 2014 — DeepSpeech, prefix beam search + LM fusion
- Aung, Thu, Oo 2024 — myOCR (iSAI-NLP)

## License

MIT License. See `LICENSE`.
