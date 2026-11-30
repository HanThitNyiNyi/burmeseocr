# Training the yayshay CRNN

## Recent improvements (v2 training pipeline)

Three changes based on observed instability in v1:

1. **Cosine LR scheduler** — starts at `--learning-rate` (default 1e-3), decays smoothly to 1% of that over all epochs. Fixes the late-training CER spikes we saw.
2. **Albumentations augmentation** — rotation ±3°, perspective, noise, blur, brightness jitter, coarse dropout. Applied to training data only, NOT to val/test.
3. **Best checkpoint selection** — now uses **mean of all val splits** instead of just alexbeatson val. Avoids overfitting to one domain.

Disable augmentation if you want: add `--no-augment`.

## Goal

Train a Burmese OCR model that handles both **printed documents** (vendor headers, totals labels) and **handwritten content** (dates, amounts, item names in receipt fill-in fields).

We produce **two trained baselines** so the final paper has a clean ablation story:

- **Experiment 1 (`--mode printed_only`)**: train on alexbeatson printed-only. How well does the architecture fit printed Burmese? How badly does it fail on real receipts (handwriting gap)?
- **Experiment 2 (`--mode mixed`)**: train on alexbeatson + BHSD, weighted-sampled 50/50. How much does adding real handwritten sentence data close the Appen receipt CER gap?

If Experiment 2 Appen CER is acceptable (< ~25%), we **ship it** and skip synthetic receipt generation.
If Experiment 2 Appen CER is still bad, we move to Phase 3 (synthetic receipts).

---

## Data used per mode

| Mode | Train pool | Val sets reported |
|---|---|---|
| `printed_only` | alexbeatson 90% (~8,154 lines) | alexbeatson val (906), Appen test (113) |
| `mixed` | alex 8,154 + BHSD 2,249, **weighted 50/50** | alex val (906), BHSD val from 10 held-out writers (500), Appen test (113) |

**BHSD val is split by WRITER, not by image** — prevents the model from memorizing a specific writer's style and inflating val CER.

---

## Running it

### Option A — Local CPU

Works, slow. 30 CPU-hours for 30 epochs of mixed training.

```powershell
cd c:\Users\ethen\Downloads\yayshay_dataset\scripts

# Experiment 1 (baseline)
python train.py --mode printed_only --epochs 30 --batch-size 8 --log-every 100

# Experiment 2 (recommended, the one that matters most)
python train.py --mode mixed --epochs 30 --batch-size 8 --log-every 100
```

Resume if interrupted:
```powershell
python train.py --mode mixed --epochs 30 --batch-size 8 --resume ..\models\checkpoints\crnn_epoch_010.pt
```

### Option B.v2 — Rerun with new improvements (Colab, recommended)

Based on the earlier runs' instability, use the new pipeline:

```python
# Experiment 1 v2 — printed-only with augmentation + LR decay
!python train.py --mode printed_only --epochs 40 --batch-size 32 --device cuda --log-every 50

# Archive it
!mv /content/drive/MyDrive/yayshay_outputs/models/checkpoints \
   /content/drive/MyDrive/yayshay_outputs/models/checkpoints_printed_only_v2
!mkdir -p /content/drive/MyDrive/yayshay_outputs/models/checkpoints

# Experiment 2 v2 — mixed with 30/70 printed/handwritten weighting
# (based on learning that 50/50 gave BHSD too much emphasis)
!python train.py --mode mixed --epochs 40 --batch-size 32 --device cuda \
    --printed-mix-weight 0.6 --log-every 50
```

Changes from v1:
- 40 epochs instead of 30 (give cosine decay time to settle)
- `--printed-mix-weight 0.6` biases toward printed (60/40 not 50/50) since v1 showed BHSD oversampling didn't help on receipts
- Augmentation is ON by default now
- Best checkpoint = mean of val splits, not alex only

Expected improvements:
- Smoother val CER (no spikes in late epochs)
- Lower absolute CER by 5–10% on Appen test

### Option B — Google Colab free T4 (~2–4 hours per experiment, free)

1. Open https://colab.research.google.com
2. Runtime → Change runtime type → T4 GPU
3. Upload `yayshay_dataset` to your Google Drive
4. In the notebook:

```python
from google.colab import drive
drive.mount('/content/drive')

!pip install albumentations rapidocr-onnxruntime openpyxl --quiet

%cd /content/drive/MyDrive/yayshay_dataset/scripts

# Experiment 1
!python train.py --mode printed_only --epochs 30 --batch-size 32 --device cuda --log-every 50

# Move the first checkpoint set aside, then
!mv ../models/checkpoints ../models/checkpoints_printed_only
!mkdir ../models/checkpoints

# Experiment 2
!python train.py --mode mixed --epochs 30 --batch-size 32 --device cuda --log-every 50
```

### Option C — RunPod / Lambda A100 (~1 hour per experiment, ~$2–5 total)

```bash
python train.py --mode printed_only --epochs 30 --batch-size 64 --device cuda
python train.py --mode mixed        --epochs 30 --batch-size 64 --device cuda
```

---

## What you'll see during training

```
=== Epoch 5/30 ===
    step    50  loss(last 100)=  1.823  skipped=0  elapsed=   62s
    step   100  loss(last 100)=  1.721  skipped=0  elapsed=  121s
    ...
  train_loss: 1.4821  (1740s)
  val_CER (alexbeatson): 0.1234 (12.34%)  (18s)
  val_CER (bhsd):        0.2812 (28.12%)  (12s)   ← mixed mode only
  val_CER (Appen held-out receipts): 0.3521 (35.21%)  (9s)
  → new best (val CER=0.1234), saved crnn_best.pt
```

- **alexbeatson CER** should drop steadily to 5–15%.
- **BHSD CER** (mixed mode only) tells you how well the model generalizes to unseen writers. Plateaus earlier than alexbeatson CER.
- **Appen CER** is the real-world number. This is what matters for shipping.

---

## Interpreting the final numbers

After both experiments finish, you'll have a table like:

```
                            alex val CER    BHSD val CER    Appen test CER
printed_only (Exp 1)        8%              —               48%
mixed        (Exp 2)        10%             22%             27%
```

### What each gap tells us

| Observation | Interpretation |
|---|---|
| Exp 1 alex val CER is low (<15%) | Architecture + hyperparameters are sound. |
| Exp 2 alex val CER is slightly worse than Exp 1 | Expected — model split capacity between printed+handwritten. |
| Exp 2 BHSD val CER is in the 15–25% range | Good. Handwriting subdomain is learning. |
| Exp 2 BHSD val CER > 30% | Model's struggling with handwriting distribution; may need more BHSD-adjacent data. |
| Exp 2 Appen CER drops substantially vs Exp 1 | Mixing handwriting helps on real receipts ✓ |
| Exp 2 Appen CER still >35% | Receipt-specific gap remains (template layouts, thermal-printer fonts). Phase 3 (synthetic receipts) is justified. |
| Exp 2 Appen CER <25% | **Ship this.** Skip synthetic generation, collect real user corrections instead. |

---

## Files produced

```
models/checkpoints/
├── crnn_epoch_001.pt       per-epoch
├── crnn_epoch_002.pt
├── ...
├── crnn_best.pt            best-val-CER (alexbeatson) checkpoint
└── history.json            per-epoch metrics (plot this)
```

**Save Experiment 1's checkpoints before running Experiment 2**, or they'll be overwritten. The `mv ../models/checkpoints ../models/checkpoints_printed_only` step handles this.

---

## Sanity run before committing

~5 minutes on CPU:

```powershell
python train.py --mode mixed --samples 300 --epochs 2 --batch-size 4 --log-every 30
```

Expected outcome: loss drops from ~20 → ~4, val CER starts moving off 100% by epoch 2. If this doesn't happen, don't start the full run — fix the issue first.

---

## Known pitfalls

1. **Loss NaN/Inf** — rare with `zero_infinity=True`. If frequent, lower learning rate to 5e-4.
2. **BHSD images with labels > 120 chars** — filtered by CTC safety guard. If training logs show many `skipped=N`, raise `MAX_LABEL_LENGTH` in `config.py`.
3. **Out of memory on Colab** — reduce `--batch-size` to 16 or 8.
4. **Weighted sampling instability** — if BHSD gets oversampled too aggressively, `--printed-mix-weight 0.4` or `0.6` tunes the ratio.
5. **openpyxl missing on Colab** — install with `!pip install openpyxl`. It's for reading the BHSD label xlsx.

---

## What to report back

After each experiment:
1. Final `val_CER (alexbeatson)`, `val_CER (bhsd)`, `val_CER (appen)` — the last 5 epochs' values
2. `history.json` (small JSON file, upload it)
3. A few `pred` vs `truth` example pairs from `evaluate.py` run on the best checkpoint

That triangle of numbers is what decides the next move.
