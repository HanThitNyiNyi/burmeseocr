# yayshay — Burmese Receipt OCR

This model is open to anyone who wants to fine-tune this model to whatever burmese-language related OCR task. This model works particularly well in printed Burmese PDFs and documents of different fonts and writing styles, further training on burmese handwritten data and mixed data (mixture of printed and handwritten documents) will help to drive down error rates for this model. This model already works particularly well for handwritten data given the sparse training set that was available to me!

CRNN + CTC + Beam Search architecture
Made with the intention of training for Myanmar (Burmese) receipt line recognition but generalizes well to general printed burmese of different fonts as shown in the results. Would perform much better with more real world burmese receipt training data. Given the heterogenous and sparse nature of burmese handwritten data that I had to work with, 19% CER is a good starting point but can be improved with access to more training data.  

This model was trained on a mix weigted random sampling batches - derived from burmese datasets found via the internet from various sources. Synthetically generated data made to match line items typically found in burmese receipts - were also geneerated from this sources. Each training batch has an equal mix of each souce including synthetic data.



## Demo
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



## Data sources (public, cite if you use them)

| Source | License | Content |
|---|---|---|
| `alexbeatson/burmese_ocr_data` | Public Domain | 9,065 printed Burmese government-doc lines |
| `DatarrX/Burmese-Handwritten-Sentence-Dataset` | CC-BY | 2,249 handwritten sentences from 64 writers |
| `PyaeLinn/myNRC-OCR_Sample-Dataset` | Apache 2.0 (gated) | 9,661 handwritten Burmese date strips from NRC cards |
| `chuuhtetnaing/myOCR` | CC-BY-NC-SA-4.0 | 23,856 printed Burmese from books/press (preprocessed fork of LULab/myOCR) |
| Appen `IMG_OCR_MYA_CN/BILLS` | Kaggle research | 5 Myanmar receipt cards (local labels) |

## Citations

Core architecture:
- Shi, Bai, Yao 2017 — CRNN for scene text recognition (TPAMI)
- Graves et al. 2006 — Connectionist Temporal Classification (ICML)
- Hannun et al. 2014 — DeepSpeech, prefix beam search + LM fusion
- Aung, Thu, Oo 2024 — myOCR (iSAI-NLP)


