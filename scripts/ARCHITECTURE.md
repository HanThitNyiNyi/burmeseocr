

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


