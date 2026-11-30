# Training VG-LC (Vision-Grounded Lattice Correction)

## What this trains

A transformer decoder that sits on top of a **frozen trained CRNN** and corrects its output by attending to:
- The CRNN's full probability lattice (preserves uncertainty, not just argmax)
- The original image patches (visual evidence for ambiguous positions)

## Prerequisites

**You need a trained CRNN checkpoint first.** From the earlier training run:
- `/content/drive/MyDrive/yayshay_outputs/models/checkpoints_printed_only_v2/crnn_best.pt`

This is the v2 printed-only model that got **23.5% Appen CER** — our best baseline.

---

## Model summary

| Component | Params | Trained? |
|---|---|---|
| CRNN (frozen) | 8.27M | No (frozen) |
| **VG-LC trainable** | **~32.5M** | **Yes** |
| Combined inference | 40.77M | — |

VG-LC consists of:
- **LatticeEncoder:** projects 178-dim CRNN lattice rows → 512-dim with positional encoding
- **VisionEncoder:** chops 32×W image into 8×8 patches → 512-dim embeddings
- **6 × decoder blocks:** each with self-attention + cross-attn to lattice + cross-attn to image + feed-forward
- **Output projection:** 512 → 180 (CRNN vocab + BOS + EOS)

---

## Colab setup (after re-uploading the fresh zip)

```python
# Cell 1: Mount + verify GPU
from google.colab import drive
drive.mount('/content/drive')
!nvidia-smi

# Cell 2: Extract fresh data + scripts
!cp /content/drive/MyDrive/yayshay_colab_upload.zip /content/
!cd /content && unzip -oq yayshay_colab_upload.zip
!ls /content/yayshay_dataset/scripts/ | grep vg_lc

# Cell 3: Install deps
!pip install openpyxl albumentations --quiet

# Cell 4: Persistent checkpoints on Drive
!mkdir -p /content/drive/MyDrive/yayshay_outputs/models/vg_lc_checkpoints
!rm -rf /content/yayshay_dataset/models
!ln -sf /content/drive/MyDrive/yayshay_outputs/models /content/yayshay_dataset/models

# Cell 5: Smoke test (2-3 min on T4)
%cd /content/yayshay_dataset/scripts
!python train_vg_lc.py \
    --crnn-checkpoint ../models/checkpoints_printed_only_v2/crnn_best.pt \
    --mode mixed --samples 300 --epochs 1 --batch-size 8 --device cuda --log-every 20
```

Check that:
- CRNN loads cleanly
- VG-LC params are ~32.5M
- Loss decreases from ~5.3 → ~3 or lower in epoch 1
- Val CER computes (even if huge)

```python
# Cell 6: Full VG-LC training (~2-3 hours on T4)
!python train_vg_lc.py \
    --crnn-checkpoint ../models/checkpoints_printed_only_v2/crnn_best.pt \
    --mode mixed --epochs 30 --batch-size 16 --device cuda \
    --printed-mix-weight 0.6 --log-every 50
```

Why `batch-size 16` not 32: VG-LC is ~4× bigger than CRNN. Autoregressive forward + backward is memory-intensive. 16 fits comfortably on T4.

```python
# Cell 7: Evaluate best VG-LC on Appen receipts + show predictions
!python evaluate_vg_lc.py \
    --crnn-checkpoint ../models/checkpoints_printed_only_v2/crnn_best.pt \
    --vg-lc-checkpoint ../models/vg_lc_checkpoints/vg_lc_best.pt \
    --split appen_test --max-samples 20 --device cuda

# Cell 8: Download history for analysis
from google.colab import files
import shutil
shutil.copy("../models/vg_lc_checkpoints/history.json", "/content/vg_lc_history.json")
files.download("/content/vg_lc_history.json")
```

---

## What the training command runs

Flags explained:

| Flag | Value | Why |
|---|---|---|
| `--crnn-checkpoint` | v2 best | Frozen lattice generator |
| `--mode mixed` | 60/40 printed/handwritten | Keep training data mix proven in v2 |
| `--epochs 30` | 30 | Transformer convergence is slower than CRNN |
| `--batch-size 16` | 16 | Fits VG-LC on T4 |
| `--learning-rate 1e-4` | default | Transformers need lower LR than CRNN |
| `--printed-mix-weight 0.6` | 0.6 | Same as v2 CRNN |

Cosine LR scheduler, Albumentations augmentation, and combined-val-CER checkpoint criterion are **all inherited from v2 train.py setup.**

---

## Expected outcomes

**If VG-LC works:**
- Train loss: starts ~5.3, drops to ~1 by epoch 10, ~0.5 by epoch 30
- Val CER: starts at ~90%+ (random at first), drops into usable range
- Target: Appen CER **12–18%** (vs CRNN alone at 23.5%)

That 5–10% absolute improvement is the paper contribution.

**If VG-LC doesn't work:**
- Loss plateaus at ~3+ → architecture or data issue
- CER stays close to 100% → decoder not learning target distribution
- Val CER worse than CRNN alone → VG-LC is hurting, not helping

If any of those happen, we debug before continuing. Most common failures:
- Tokenizer BOS/EOS mismatch (check that VG-LC vocab = CRNN vocab + 2)
- Teacher-forcing offset off-by-one (check decoder_input[:-1] vs decoder_target[1:])
- LR too high → loss NaN

---

## What to send back after training

1. `vg_lc_history.json` (per-epoch train loss + val CERs)
2. The final 10 lines of training output (confirms final metrics)
3. Output of Cell 7 evaluation (predictions compared with v2 CRNN baseline)

With those three, we can measure whether VG-LC actually helped, and by how much.

---

## Notes for the paper

If VG-LC works, the paper story is:
- **Baseline:** v2 CRNN = 23.5% Appen CER
- **Our contribution:** VG-LC adds vision-grounded lattice correction → X% Appen CER
- **Ablation:** VG-LC without lattice cross-attn (image only) vs. without image cross-attn (lattice only) vs. full VG-LC
- **Novel claim:** First architecture to combine CTC lattice preservation + visual re-grounding for low-resource script OCR

The ablation experiments (variants of VG-LC with one or the other cross-attention disabled) are what reviewers will want to see to validate the "both streams matter" claim.
