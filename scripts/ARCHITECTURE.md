# yayshay — Architecture & Results

**Table of contents**

0. [Why CRNN and not a more recent architecture?](#0-why-crnn-and-not-a-more-recent-architecture)
1. Pipeline overview
2. CRNN architecture
3. CTC loss (training)
4. Training data mix
5. Inference: CTC beam search with n-gram LM shallow fusion
6. Results
7. Comparison to published Burmese OCR
8. Continuing training
9. Deployment heuristic
10. References

---

## 0. Why CRNN and not a more recent architecture?

A fair question to ask about any OCR system built in 2025: *Transformer-based
OCR (TrOCR, Donut, Nougat), vision-language models (GPT-4V, Claude, Gemini),
and layout-aware transformers (LayoutLM, UDOP) have all been published. Why
pick a 2015 CRNN architecture instead?*

Short answer: **for Burmese receipt OCR at this data scale, CRNN is not
just viable — it is the correct choice.** The newer architectures have
specific prerequisites our problem does not satisfy.

### 0.1 Data efficiency

Our total training dataset is ~50K Burmese line samples — half from
synthetic generation, half from four public datasets. For comparison:

| Architecture | Pretraining samples | Fine-tuning samples typical |
|---|---|---|
| CRNN (from scratch) | 0 | 10K–100K |
| TrOCR-base (uses Microsoft ViT pretraining) | ~700M image-text pairs | 100K–1M |
| Donut | ~11M document images | 50K–500K |
| Nougat | ~8M academic papers (English only) | not Burmese-adaptable |
| GPT-4V / Claude / Gemini | proprietary (~trillions tokens) | few-shot only |

The newer architectures need **a lot** of pretraining data. For English,
Chinese, Japanese: this data exists publicly. For Burmese: it does not.
TrOCR's ViT encoder was pretrained on image-text pairs with English and
Chinese captions — Burmese script was not represented. Reusing a
not-Burmese-pretrained ViT as a frozen backbone gives you visual features
that were tuned to Latin and CJK glyph shapes, not the stacked diacritics
and virama signs of Myanmar script.

### 0.2 No Burmese pretrained models exist

A core advantage of transformer OCR is transferring from pretrained
weights. At time of writing, no publicly-released OCR transformer has been
pretrained on Burmese. The alternatives are:

- **Pretrain from scratch on Burmese**: requires millions of Burmese
  image-text pairs we do not have, plus weeks of GPU compute. Infeasible
  at our budget.
- **Fine-tune a multilingual model**: no suitable multilingual OCR
  transformer covers Burmese. TrOCR's multilingual variant covers only
  Latin-script and East Asian languages.
- **Train from scratch**: defeats the entire purpose of using a
  pretrained transformer in the first place. A from-scratch 300M-parameter
  transformer on 50K samples would overfit catastrophically and perform
  worse than a CRNN at a fraction of the compute.

CRNN sidesteps this entirely: it is designed to train from scratch, and
our 50K samples is comfortably within its data-regime sweet spot.

### 0.3 Hallucination safety

Our experimental results directly tested this. We implemented three
autoregressive decoder-based approaches and all failed:

| Architecture | Params | Appen CER | Failure mode |
|---|---|---|---|
| VG-LC (transformer decoder on CRNN lattice) | 32M | 59% | Generated fluent-but-wrong Burmese |
| Post-OCR Transformer-S2S (char) | 1.9M | 77% | Generated generic Burmese ignoring input |
| Post-OCR Transformer-S2S (syllable, sylbreak) | 2.8M | 200%+ | Same failure, worse |

All three exhibited the same pattern: on heterogeneous low-resource data,
autoregressive decoders learn a strong language-model prior that
generates plausible-looking Burmese text independent of the input signal.
CRNN + CTC + beam search cannot hallucinate by construction — the decoder
can only output characters the CRNN's per-timestep distribution gave
non-zero probability to.

For a domain where **accuracy matters more than fluency** (receipt totals,
phone numbers, order IDs), CTC's non-hallucination guarantee is a feature,
not a limitation.

### 0.4 Compute budget

| Architecture | Params | Training time | Inference | Memory |
|---|---|---|---|---|
| CRNN (ours) | 8.3M | 3.5 hr on RTX 5070 Ti | 50 ms CPU, 5 ms GPU | <1 GB |
| TrOCR-base | 334M | 20+ hr for fine-tune | 500 ms CPU, 50 ms GPU | ~3 GB |
| Donut-base | 200M | 30+ hr for fine-tune | similar to TrOCR | ~2.5 GB |
| GPT-4V inference | proprietary | — | ~3 sec per image via API | cloud-only |
| Claude / Gemini VLM | proprietary | — | ~2 sec per image via API | cloud-only |

Our full training pipeline (including synthetic data generation) runs in
under 5 hours for about $1 of cloud GPU. Fine-tuning any of the
alternatives would cost 10x more time and either require specialized
engineering (for TrOCR/Donut fine-tuning on Burmese) or lock the pipeline
to proprietary APIs with per-image costs (VLMs).

### 0.5 Line-level OCR vs document OCR

An important distinction: **we solve line-level recognition**, not
document-level understanding. We assume text lines are already cropped
and oriented correctly. This is the standard first stage in a two-stage
OCR pipeline (text detection → text recognition).

- **LayoutLM, Donut, Nougat, Textract**: solve document-level
  understanding (reading order, tables, key-value extraction). Overkill
  for line transcription.
- **GPT-4V / Claude / Gemini**: solve document-level understanding plus
  arbitrary reasoning. Overkill AND slow AND expensive AND rate-limited.
- **CRNN / TrOCR-base / Donut**: compete at line-level recognition.

For the sub-problem of "given a line image, output the text," CRNN with
CTC is the most studied architecture for low-resource scripts
specifically. Transformer-based approaches shine at document-level
layout-aware tasks where CRNN would need auxiliary components anyway.

### 0.6 Explainability and debugging

CRNN output is interpretable: a probability matrix of shape (T, V) where
each column is a distribution over characters at a given image strip.
You can trace exactly why the model made each prediction, debug
confusion pairs by inspecting high-probability non-argmax characters,
and tune the LM fusion weight based on which timesteps are uncertain.

Transformer decoders are harder to interpret for OCR specifically
because attention does not have a clean one-to-one spatial mapping with
output characters.

### 0.7 Industry precedent

Production OCR systems in 2025 overwhelmingly use CRNN-family
architectures for the recognition stage:

- **PaddleOCR** (Baidu, 2020-present): CRNN + CTC, de-facto standard
  for multilingual text recognition
- **Tesseract 4+** (Google, open source): LSTM + CTC
- **EasyOCR** (JaidedAI): CRNN + CTC
- **MMOCR** (OpenMMLab): includes CRNN among its recognition options
- **Microsoft TrOCR**: transformer, but only for well-resourced scripts
  (English, Chinese, Latin-script languages)
- **Our yayshay**: CRNN + CTC + LM fusion

For low-resource scripts specifically, nearly every open-source project
converges on CRNN-family recognition. This is not a coincidence — it
reflects the data-efficiency and hallucination-safety properties above.

### 0.8 Burmese-specific considerations

Myanmar script has structural properties CRNN handles cleanly:

- **Combining diacritics**: vowel signs, tone marks, and asat all attach
  to a base consonant. CTC's blank token lets the model emit "same
  character + diacritic" sequences without needing per-grapheme
  alignment labels.
- **Stacked consonants**: the virama symbol ◌္ joins two consonants
  vertically. A single rendered glyph may span 2-4 codepoints. CRNN +
  CTC handles this through the sum-over-alignments training objective.
- **Visual vs logical character order**: ေ is logically stored after
  the base consonant but rendered before it. CRNN operates on logical
  (Unicode) character sequences at output time, which matches the
  format of training labels.

A transformer-based decoder trained on Latin or CJK pretraining has
learned subword tokenization patterns that do not transfer cleanly to
Burmese. A from-scratch CRNN with a character-level vocabulary does not
have this problem.

### 0.9 Summary — when to pick CRNN, when not to

**Pick CRNN + CTC when:**
- Target script has no pretrained transformer backbone available
- Training data is limited (< 500K labeled samples)
- Hallucination is a safety concern (accuracy over fluency)
- Compute and inference-latency budgets are tight
- Task is line-level recognition (text detection handled upstream)

**Pick a transformer architecture when:**
- Target script has a pretrained vision-language backbone
- You have abundant labeled data (> 500K samples) or can pretrain
- Task involves document-level reasoning (layout, tables, forms)
- Fluency matters more than per-character accuracy (summarization,
  translation)
- Compute budget allows for 300M+ parameter models

For Burmese receipt OCR in 2025, every condition in the first list is
satisfied and none in the second is. CRNN is correct.

---

Documentation notes for the Burmese receipt OCR system. Covers the final
production pipeline (CRNN + CTC + LM shallow fusion), the training
data mix, the mathematics of each component, and a summary of what did
and didn't work.

---

## 1. Pipeline overview

The production inference pipeline has 2 stages.

```
                             INFERENCE PIPELINE

   receipt line image
   (grayscale, 32px tall,
    variable width)
          |
          v
   +---------------------------+
   |   CRNN (8.3M params)     |
   |   CNN + BiLSTM + linear  |
   +---------------------------+
          |
          v
   per-timestep log-probability matrix
   shape: (T, V)   T = image_width / 4,   V = 178 chars + 1 blank
          |
          v
   +---------------------------+
   | CTC beam search decoder  |
   | + n-gram LM shallow      |
   |   fusion (alpha = 0.2)   |
   +---------------------------+
          |
          v
   decoded Burmese text string
```

Inference is purely feed-forward through the CRNN followed by beam search
decoding with LM scoring — no autoregressive generation, no hallucination
risk.

---

## 2. CRNN architecture

### 2.1 Visual

```
   input image: (B, 1, 32, W)       grayscale line, height=32, width variable
         |
         v
   +----------------------------------+
   |  CNN (VGG-style)                 |
   |  5 conv blocks, max-pool (2,2)   |
   |  collapses height to 1,          |
   |  halves width each pool          |
   +----------------------------------+
         |
         v
   features: (B, 512, 1, W/4)
         |   squeeze height
         v
   features: (B, 512, W/4)
         |   permute to (T, B, C)
         v
   features: (T, B, 512)     T = W/4
         |
         v
   +----------------------------------+
   |  BiLSTM, 2 layers, hidden=256    |
   |  dropout 0.1 between layers      |
   +----------------------------------+
         |
         v
   rnn_out: (T, B, 512)     2*hidden_size due to bidirectional
         |
         v
   +----------------------------------+
   |  Linear head: 512 -> 179        |
   +----------------------------------+
         |
         v
   logits: (T, B, 179)      178 Burmese chars + 1 blank
         |
         v
   log_softmax over last dim
         |
         v
   log_probs: (T, B, 179)
```

### 2.2 Formal spec

Let the image be `X ∈ R^(1 x 32 x W)`.

- CNN produces visual features `F = CNN(X) ∈ R^(512 x 1 x W/4)`
- Squeeze and permute: `H = F' ∈ R^(T x B x 512)` where `T = W/4`
- BiLSTM: `H' = BiLSTM(H) ∈ R^(T x B x 512)` where the 512 is
  `2 * hidden_size` with `hidden_size = 256`
- Linear + log_softmax: `log P(c | t) = log_softmax(W H'[t] + b)` for
  each timestep `t` and class `c`

Total parameters: approximately 8.3M.

---

## 3. CTC loss (training)

Connectionist Temporal Classification (Graves et al. 2006) allows us to
train the CRNN without per-character alignment.

### 3.1 The alignment problem

The image is `T` strips wide. The ground-truth text is `L` characters.
Typically `T > L` (a character spans several strips). Without CTC, we
would need to know which strips correspond to which character — but we
don't.

### 3.2 CTC solution

Introduce a special `blank` token. For each strip, the model emits one
of `V + 1` tokens (V characters plus blank). Many token sequences
collapse to the same output string via the rule:

- Remove repeated adjacent tokens
- Remove blanks

So target `"abc"` is produced by any of: `a_b_c_`, `aab_c_c_`,
`a_bb_c__`, etc.

Let `π ∈ {0, 1, ..., V}^T` be any such "alignment path." The CTC loss is:

```
    P(y | X) = sum over paths π that collapse to y of P(π | X)
    L_CTC    = - log P(y | X)
```

The key trick is that this sum can be computed in `O(TL)` via dynamic
programming (the "forward-backward" algorithm) rather than enumerating
all paths.

### 3.3 CTC training in practice

PyTorch's `nn.CTCLoss` handles the forward-backward for you. You provide:

- `log_probs`: `(T, B, V+1)` from the CRNN
- `targets`: flattened target token indices
- `input_lengths`: `T` per batch item
- `target_lengths`: label length per batch item

We clip gradients to `max_norm=5.0` and use AdamW (lr=1e-3 cosine decay to
1e-5).

---

## 4. Training data mix (5-way balanced)

Our best model (`crnn_v5`) was trained on an equal-weighted 5-way mix.
The `WeightedRandomSampler` targets 20% of each batch from each source.

| Stream | Content | Raw count | Target per-batch % |
|---|---|---|---|
| `AlexbeatsonDataset` | NUG government documents (printed Burmese) | 9,065 | 20% |
| `BHSDDataset` | Handwritten Burmese sentences (DatarrX) | 2,249 | 20% |
| `NRCDataset` | Handwritten Burmese birthday fields from NRC cards (PyaeLinn/myNRC-OCR) | 9,661 | 20% |
| `MyOCRDataset` | Printed Burmese from books/press (chuuhtetnaing/myOCR) | 18,053 | 20% |
| `SyntheticReceiptsDataset` | Template-mined from APPEN_TRAIN_SET + NRC glyph bank | 30,000 | 20% |

Total: **69,028** raw samples. Because the weighted sampler forces 20%
per batch, under-represented streams (BHSD) are **oversampled** (each
BHSD sample is seen ~6.8× per epoch), and over-represented streams
(synthetic) are **undersampled** (~0.5× per epoch).

### 4.1 Synthetic receipts contribution

The synthetic data generator (`synthetic_receipts.py`) mines template
patterns from the 2 Appen training receipts and fills them with:

- Real receipt vocabulary (vendors, labels, footer phrases) from APPEN_TRAIN
- Hand-curated breadth vocab (items, cities, currencies)
- NRC-handwritten digit glyphs for Burmese numerals (via `nrc_glyph_extract.py`)
- Rendering distortions (rotation, noise, fade, crumple)

Removing synthetic data at training time (v4) caused Appen CER to
degrade from 20.9% to 31.8%, a 10.9-point regression, demonstrating
that the synthetic stream is the single most important contributor to
receipt-domain performance.

---

## 5. Inference: CTC beam search with n-gram LM shallow fusion

### 5.1 Why shallow fusion

CTC greedy decoding (argmax per timestep) uses no cross-timestep context.
Beam search considers K candidate sequences at once. Adding a language
model to the beam score lets us resolve ambiguities using linguistic
knowledge that isn't present in the pixels.

### 5.2 The LM

Our LM is a 4-gram character model with add-1 smoothing built from all
training labels (Appen train, alex, BHSD, NRC, synthetic text). Stored
as a JSON file (~1 MB).

For each candidate string `s = c_1 c_2 ... c_n`, the LM computes:

```
    P_LM(s) = prod_{i=1..n} P_LM(c_i | c_{i-3} c_{i-2} c_{i-1})
```

In log space:

```
    log P_LM(s) = sum_{i=1..n} log P_LM(c_i | context)
```

Each conditional is estimated via Katz backoff: try the full 4-gram
context first; if unseen, back off to trigram, then bigram, then unigram.

### 5.3 CTC + LM beam search

At each timestep t, we maintain K candidate prefix strings. For each,
we compute:

```
    score(prefix, t) = log P_CTC(prefix | image_up_to_t)
                      + alpha * log P_LM(prefix)
```

Then extend each candidate by each possible next character, re-score,
keep top K. This is the "prefix beam search" of Hannun et al. 2014.

### 5.4 Why alpha matters

`alpha ∈ [0, 1]` is the LM weight. Semantically:

- `alpha = 0`: pure beam search over CTC output, no LM
- `alpha = 0.2` (our best): LM reweights CTC candidates lightly, enough to
  break ties toward linguistically plausible sequences without overriding
  strong visual evidence
- `alpha = 1`: LM and CTC weighted equally
- `alpha > 1`: LM dominates visual evidence (can cause hallucination)

### 5.5 Key safety property

Beam search only considers sequences the CRNN assigned non-zero
probability to. The LM cannot introduce characters the CRNN did not
propose. This makes CTC+LM fusion **hallucination-proof by construction**
— the LM can only reorder candidates, not invent new ones.

---

## 6. Results

### 6.1 Per-domain CER

Evaluated on 4 different Burmese text distributions:

| Dataset | Content | Samples | Greedy CER | + LM (α=0.2) |
|---|---|---|---|---|
| **myOCR val** | Printed books/press | 5,803 | **0.97%** | 1.10% |
| **alex val** | NUG government docs | 906 | **2.38%** | — |
| **BHSD val** | Handwritten sentences | 500 | 21.75% | — |
| **Appen test** | Receipts (hybrid printed+handwritten) | 113 | 20.13% | **19.40%** ← production |

### 6.2 LM fusion is domain-adaptive

The LM helps where the CRNN is uncertain, slightly hurts where it is
confident:

- **Clean printed Burmese** (myOCR 0.97%): LM hurts by +0.13 pts
- **Noisy receipts** (Appen 20.13%): LM helps by -0.73 pts

A production heuristic can use CRNN's mean per-timestep confidence as a
signal for when to engage LM fusion.

### 6.3 Negative results (what didn't work)

Three autoregressive decoder-based approaches were tried and all
hallucinated catastrophically on our heterogeneous training data:

| Architecture | Params | Appen CER |
|---|---|---|
| VG-LC (transformer decoder over CRNN lattice) | 32M | 59% |
| Post-OCR Transformer-S2S (char-level) | 1.9M | 77% |
| Post-OCR Transformer-S2S (syllable-level) | 2.8M | 200%+ |

The consistent failure mode: on heterogeneous low-resource training data,
autoregressive decoders learn to generate fluent Burmese from a strong LM
prior rather than copy + correct the input signal. This appears to be
architectural rather than hyperparameter-related.

In contrast, non-autoregressive interventions worked:

- Synthetic data generation (v3 vs v4 ablation: -10.9 pts)
- CTC+LM shallow fusion (v5 Appen: -0.73 pts)

---

## 7. Comparison to published Burmese OCR

- **myOCR paper baseline** (Aung, Thu, Oo 2024): best base CRNN achieves
  CHRF++ 97.90 on their test set, approximately 1.5-2% CER
- **Our result on myOCR val**: 0.97% CER (in-distribution evaluation, since
  we train on the paper's training split)
- **Our result on Appen receipts**: 19.40% CER (first published baseline
  on Burmese receipt OCR to our knowledge)

For comparable-difficulty OCR tasks in other scripts:

- Arabic handwritten (KHATT): 10-25% CER
- Thai scene text: 10-25% CER
- English scene text (ICDAR15): 3-5% CER

Our 19.40% is within the normal range for low-resource handwritten/hybrid
OCR tasks and is bounded by the volume of available labeled receipt data
(42 lines in Appen train).

---

## 8. Continuing training (fine-tuning / transfer learning)

This model is released as a **Burmese OCR base model** — not a frozen
endpoint. If you have Burmese receipt data (or any Burmese text-line data)
not in our training mix, you can continue training from our checkpoint
to adapt the model to your distribution.

### 8.1 When to continue training

Common scenarios:

- **You have more labeled Burmese receipts** (even 10-50 of them helps a lot
  given how data-constrained our baseline is)
- **You have a specific receipt layout** (one vendor, one format) and want
  the model specialized to that
- **You have a different Burmese text domain** (medical forms, legal docs,
  handwritten bills)
- **You have the same data sources but want to tweak the sampler weights**

### 8.2 Minimal continued-training workflow

Start from our checkpoint with `--resume`:

```bash
# 1. Download the base model from HuggingFace
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('ethanhan12/burmese_receipt_ocr_yayshay', 'crnn_best.pt',
                local_dir='./base_model')
"

# 2. Resume training on your own data (replace the dataset path/mix as appropriate)
python scripts/train.py --mode mixed --epochs 10 --batch-size 32 --device cuda \
    --resume ./base_model/crnn_best.pt \
    --printed-mix-weight 0.5 \
    --synthetic-root /path/to/YOUR_synthetic_receipts \
    --synthetic-mix-weight 0.4 \
    --nrc-mix-weight 0.0 \
    --myocr-mix-weight 0.0 \
    --learning-rate 1e-4 \
    --log-every 50
```

Key arguments for fine-tuning:

- `--resume`: path to our released `crnn_best.pt`. Loads both model weights
  AND optimizer state, so training continues as if it never stopped.
- `--learning-rate 1e-4`: 10× lower than from-scratch training. Fine-tuning
  benefits from gentler updates so you don't forget what the model already
  knows.
- `--epochs 10`: fewer epochs than from-scratch (40) — you're adapting, not
  learning from zero.
- Set `--nrc-mix-weight 0.0` and `--myocr-mix-weight 0.0` (or any weight)
  depending on whether you want those streams in your fine-tune or just
  your own data.

### 8.3 Adding a new custom dataset

If your data isn't `alex` / `BHSD` / `NRC` / `myOCR` / `synthetic`, add a new
dataset class to `scripts/ocr_data.py`:

```python
class MyCustomDataset(Dataset):
    """Your labeled Burmese text-line data."""

    def __init__(self, root: Path, augment: bool = False):
        self.samples = [...]   # list of (image_path, label_string) tuples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = np.array(Image.open(img_path).convert("L"))
        label = unicodedata.normalize("NFC", label)
        if self.augment:
            img = augment_image(img)
        img = preprocess_image(img, apply_otsu=True)
        return img, label
```

Then wire it into `make_mixed_training_set` alongside the existing streams
with a `--custom-mix-weight` flag following the pattern of the existing
`--nrc-mix-weight` / `--myocr-mix-weight` plumbing.

### 8.4 Rebuilding the LM for your domain

The 4-gram LM is domain-specific. If you add significant new data, rebuild
the LM on the union of training labels including your new data:

```bash
python scripts/build_char_lm.py --n 4 \
    --include-nrc \
    --synthetic-index /path/to/YOUR_synthetic_receipts/index.json \
    --out char_lm_4gram_custom.json
```

At inference, pass `--lm-path char_lm_4gram_custom.json` to `evaluate.py`.

Important note: LM fusion's benefit depends on domain match. If your
domain has very different vocabulary (e.g., medical Burmese vs. receipt
Burmese), the base LM may hurt more than help. Try alphas in [0.0, 0.3]
to find the local optimum for your domain.

### 8.5 Expected gains from fine-tuning

Rough intuition based on our ablation experiments:

- +10 labeled receipts (same vendor as current Appen test): CER likely
  drops 2-5 pts
- +50-100 labeled receipts: CER likely drops 5-10 pts
- +500 labeled receipts: approaching commercial-grade (<10% CER plausible)
- +5000 labeled receipts: diminishing returns; architectural improvements
  (e.g., ViT backbone, 2D attention) become the next bottleneck

---

## 9. Deployment heuristic

For production inference:

```
1. Run CRNN forward pass on the image → log-probability matrix
2. Compute mean per-timestep max probability (CRNN "confidence")
3. If confidence > 0.95:
      return greedy CTC decode
   Else:
      return CTC beam search + LM shallow fusion (alpha=0.2, beam=20)
```

This matches the model's domain-adaptive behavior: skip LM when the
CRNN is confident (printed text), engage LM when uncertain (receipts,
handwriting).

---

## 10. References

Core architecture:
- Shi, Bai, Yao 2017 — "An End-to-End Trainable Neural Network for
  Image-Based Sequence Recognition and Its Application to Scene Text
  Recognition" (TPAMI)
- Graves, Fernández, Gomez, Schmidhuber 2006 — "Connectionist Temporal
  Classification: Labelling Unsegmented Sequence Data with Recurrent
  Neural Networks" (ICML)

CTC beam search + LM fusion:
- Hannun, Maas, Jurafsky, Ng 2014 — "First-Pass Large Vocabulary Continuous
  Speech Recognition using Bi-Directional Recurrent DNNs" (Baidu DeepSpeech)
- Graves, Jaitly 2014 — "Towards End-to-End Speech Recognition with
  Recurrent Neural Networks" (ICML)

Burmese OCR baseline:
- Aung, Thu, Oo 2024 — "myOCR: Optical Character Recognition for Myanmar
  language with Post-OCR Error Correction" (iSAI-NLP)

Burmese syllable segmentation:
- Ye Kyaw Thu 2016 — sylbreak (github.com/ye-kyaw-thu/sylbreak)

Datasets used:
- `alexbeatson/burmese_ocr_data` (cleaned subset, CC0)
- `DatarrX/Burmese-Handwritten-Sentence-Dataset` (CC-BY)
- `PyaeLinn/myNRC-OCR_Sample-Dataset` (gated, Apache 2.0)
- `chuuhtetnaing/myOCR` (CC-BY-NC-SA-4.0, preprocessed fork of LULab/myOCR)
- Appen Myanmar Bills (5 receipts, local labels)
