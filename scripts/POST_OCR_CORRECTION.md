# Post-OCR Correction (Transformer-S2S)

A sequence-to-sequence Burmese text corrector, trained on (noisy CRNN output
→ ground truth) pairs. Applied as a post-processing step after the CRNN
produces its text. Matches the architecture used in the myOCR paper
(Aung, Thu, Oo 2024, iSAI-NLP), with **two tokenization options**:

- **char-level** (default): simpler, no dependencies, hallucinates on
  heterogeneous training data in our experience.
- **syllable-level** (`--tokenize syllable`): uses the same sylbreak
  segmentation the myOCR paper used. Shorter sequences, more constrained
  attention — less prone to the degenerate-generation failure mode.

## Key properties

| | Our LM fusion (CTC+n-gram) | Post-OCR Transformer-S2S |
|---|---|---|
| Stage | Inference-time rescoring of CTC beams | Post-processing of final decoded text |
| Input | Per-timestep character distribution | Final CRNN decoded string |
| Can invent new chars? | **No** — reweights CRNN candidates only | **Yes** — generates any sequence |
| Training needed? | No (count n-grams once) | Yes (~30 min) |
| Params added | 0 (lookup table) | 1.9M (small transformer) |
| Hallucination risk | None | Low (text-only, small model, CRNN-error-constrained training data) |
| Strengths | Char-level visual ambiguity | Systematic CRNN error patterns (confusion pairs) |

They're **complementary**, not redundant. LM fusion fixes visual ambiguity at
decode time; Post-OCR S2S fixes learned systematic errors at post-processing.

## Architecture

Character-level Transformer encoder-decoder, matching myOCR paper's config:

- 4-layer encoder + 4-layer decoder
- d_model = 128, 4 attention heads, FFN dim 512
- Dropout 0.1, label smoothing 0.1
- Pre-norm layers (more stable than post-norm for small models)
- Vocab = CRNN vocab (178) + BOS + EOS = 180 tokens; PAD = 0 (reuses blank)

Total: **~1.9M params** (vs. our 8M CRNN and the 32M VG-LC that failed).

## Papers

- **Aung, Thu, Oo 2024** — "myOCR: Optical Character Recognition for Myanmar
  language with Post-OCR Error Correction" (iSAI-NLP 2024). Best base model
  (CRNN+BiLSTM, 9000 iter) achieved WER 9.18%; +Transformer-S2S correction
  dropped WER to 0.66% — a **~93% relative error reduction**.
- **Vaswani et al. 2017** — "Attention is All You Need" (NeurIPS 2017) for
  transformer architecture
- **Yasin et al. 2023** — "Transformer-Based Neural Machine Translation for
  Post-OCR Error Correction in Cursive Text" (ICDAR workshop) for the
  general Post-OCR-as-translation framing

## Usage — syllable mode (recommended if char failed)

Follows the same 3-step process as char mode but builds a syllable vocab
between steps 1 and 2.

```bash
# Step 1 — generate (pred, truth) pairs (same as char mode)
python post_ocr_data.py \
    --crnn-checkpoint ../models/checkpoints_v4_no_stn/crnn_best.pt \
    --out post_ocr_pairs_v4.jsonl --batch-size 32 --device cuda

# Step 1b — build the syllable vocab from the pairs
python build_syllable_vocab.py \
    --pairs post_ocr_pairs_v4.jsonl \
    --out syllable_vocab.json

# Step 2 — train with syllable tokenization
python train_post_ocr.py \
    --pairs post_ocr_pairs_v4.jsonl \
    --tokenize syllable --syllable-vocab syllable_vocab.json \
    --epochs 30 --batch-size 64 --device cuda \
    --out ../models/post_ocr_syllable_v4

# Step 3 — evaluate on Appen (need both the checkpoint + the syllable vocab)
python evaluate.py --checkpoint ../models/checkpoints_v4_no_stn/crnn_best.pt \
    --post-ocr-checkpoint ../models/post_ocr_syllable_v4/post_ocr_best.pt \
    --post-ocr-syllable-vocab syllable_vocab.json \
    --split appen_test --device cuda
```

Syllable vocab size is typically 2-5K syllables for Burmese training labels.
The model becomes slightly larger (embedding layer scales with vocab size)
but shorter sequences keep training fast.

## Usage — char mode

### Step 1 — build the correction corpus (~5-10 min)

Run the trained CRNN over all training data, pair its (greedy) output with
ground truth. STN is auto-detected from the checkpoint.

```bash
python post_ocr_data.py \
    --crnn-checkpoint ../models/checkpoints_v4_no_stn/crnn_best.pt \
    --out post_ocr_pairs.jsonl \
    --batch-size 32 \
    --device cuda
```

Expected output — ~30K-37K pairs after skipping already-correct lines:

```
Done. Processed 38122 samples, kept 32847 pairs (skipped 5100 already-correct, 175 empty).
Wrote 32847 pairs to .../post_ocr_pairs.jsonl  (XX MB)
```

### Step 2 — train the corrector (~30 min on 5070 Ti)

```bash
python train_post_ocr.py \
    --pairs post_ocr_pairs.jsonl \
    --epochs 30 --batch-size 64 \
    --device cuda \
    --out ../models/post_ocr_corrector
```

Watch for:
- `train_loss` decreasing from ~3.0 → ~0.5 over 30 epochs
- `val_CER (raw CRNN)` staying around baseline
- `val_CER (post-corrected)` dropping below baseline
- `Δ (improvement)` becoming more negative (bigger = better correction)

Early stopping kicks in after 5 epochs without val-CER improvement.

### Step 3 — evaluate on Appen test

Add `--post-ocr-checkpoint` to any `evaluate.py` call:

```bash
# CRNN alone, greedy
python evaluate.py \
    --checkpoint ../models/checkpoints_v4_no_stn/crnn_best.pt \
    --split appen_test --device cuda

# CRNN + Post-OCR S2S
python evaluate.py \
    --checkpoint ../models/checkpoints_v4_no_stn/crnn_best.pt \
    --post-ocr-checkpoint ../models/post_ocr_corrector/post_ocr_best.pt \
    --split appen_test --device cuda

# CRNN + LM fusion + Post-OCR S2S (stacks everything)
python evaluate.py \
    --checkpoint ../models/checkpoints_v4_no_stn/crnn_best.pt \
    --lm-path char_lm_4gram.json --lm-alpha 0.3 --beam-width 20 \
    --post-ocr-checkpoint ../models/post_ocr_corrector/post_ocr_best.pt \
    --split appen_test --device cuda
```

## Expected gains

| Config | Expected Appen CER |
|---|---|
| CRNN v4 greedy baseline | ~20% |
| CRNN v4 + LM fusion | 15–18% |
| CRNN v4 + Post-OCR S2S | **13–17%** |
| CRNN v4 + LM fusion + Post-OCR S2S | **12–15%** (if complementary) |

If S2S helps substantially more than LM fusion, you have a cleaner paper
story aligned with the myOCR literature: "we extended their best approach
to handwritten receipt text."

## Failure modes to watch for

If `val_CER (post-corrected)` is HIGHER than `val_CER (raw CRNN)`:
- Model is hallucinating — generating plausible-looking but wrong Burmese
- Same failure as VG-LC. Can happen even on small transformers in low-data regime
- Mitigations: raise label smoothing to 0.2, lower learning rate to 5e-5,
  reduce decoder depth to 2 layers

If training loss plateaus high (>2.0 by epoch 5):
- Not enough training signal — the CRNN is too accurate on training data
- Try running CRNN with augmentation=True to produce noisier pseudo-errors
- Or use a lower-accuracy CRNN checkpoint for data generation

## Risk comparison vs VG-LC (the thing that failed)

Why we expect this to work when VG-LC didn't:

- **Smaller model** (1.9M vs 32M params → much less overfitting)
- **Text-only input** (no image cross-attention means no cross-modal
  hallucination; the problem domain is text correction, not translation)
- **Training data perfectly matched** (CRNN's actual error patterns, not
  synthetic generic errors)
- **Smaller hypothesis space** (character-level with tiny Burmese vocab vs
  full image-feature → text)

But: it CAN still hallucinate. Always run the "baseline" and "corrected"
numbers on Appen test. If corrected > baseline, drop the corrector.
