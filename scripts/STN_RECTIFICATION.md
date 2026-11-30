# STN-TPS rectification for CRNN

A learnable Thin-Plate-Spline Spatial Transformer that sits in front of the
CRNN backbone and geometrically rectifies curved / skewed / perspective-warped
text. Trained end-to-end via the existing CTC loss — no separate rectification
supervision.

## Architecture

```
input (B, 1, 32, W)
     ↓
[STN_TPS]
   ├─ LocalizationNetwork: CNN → 2K control-point coords
   ├─ TPSGridGenerator: TPS math → sampling grid
   └─ F.grid_sample: differentiable bilinear sampling
     ↓
rectified (B, 1, 32, W)       ← same shape as input, content un-warped
     ↓
[existing CRNN: CNN → BiLSTM → CTC head]
```

Params added: **~1.7M** (on top of 8.3M CRNN). K=20 control points.

Initialized as **identity transform** (control points on a straight boundary),
so the untrained STN passes input through unchanged. Gradients from CTC loss
then teach it to warp.

## Papers

- **Jaderberg, Simonyan, Zisserman 2015** — Spatial Transformer Networks (NeurIPS)
- **Shi, Wang, Lyu, Yao, Bai 2016** — RARE (CVPR): first STN for scene text
- **Shi, Yang, Wang, Lyu, Yao, Bai 2019** — ASTER (TPAMI): TPS-STN specifically

## Usage

### Training with STN

```bash
python train.py --mode mixed --epochs 40 --batch-size 32 --device cuda \
    --use-stn \
    --printed-mix-weight 0.6 \
    --synthetic-root /workspace/synthetic_receipts \
    --synthetic-mix-weight 0.4 \
    --nrc-mix-weight 0.15 \
    --log-every 100 2>&1 | tee crnn_stn.log
```

New flags:
- `--use-stn` — adds STN front-end
- `--stn-control-points 20` — number of TPS control points (default 20)

Confirm STN is active in the startup log:
```
Building CRNN  (use_stn=True)...
```

### Evaluating with STN

**No special flag needed** — `evaluate.py` auto-detects STN from the checkpoint:

```bash
python evaluate.py \
    --checkpoint ../models/checkpoints_stn/crnn_best.pt \
    --split appen_test --device cuda
```

### Evaluating STN + CTC-LM fusion (best setup)

Combines both interventions:

```bash
python evaluate.py \
    --checkpoint ../models/checkpoints_stn/crnn_best.pt \
    --split appen_test --device cuda \
    --lm-path char_lm_4gram.json --lm-alpha 0.3 --beam-width 20 \
    2>&1 | tee eval_stn_lm.log
```

## When STN helps (and when it doesn't)

**Helps**:
- Perspective-warped receipts (text appears trapezoidal)
- Crumpled / wavy paper causing character height variation along the line
- Slight rotation of the line crop
- Receipts photographed at an angle

**Doesn't help**:
- Already-axis-aligned clean scans (STN learns identity transform anyway)
- Severe distortion where whole characters are missing from the crop
- Noise/blur that doesn't involve geometric distortion

Appen test set labels (from config.py):
```python
APPEN_TEST_SET = {
    "MYANMAR_RECEIPT_051680",   # hybrid
    "MYANMAR_RECEIPT_051681",   # hybrid
    "MYANMAR_RECEIPT_051687",   # hybrid (crumpled)   ← STN target
}
```

The crumpled receipt is the primary beneficiary.

## Expected gains

| Config | Expected Appen CER |
|---|---|
| CRNN baseline (greedy) | 20.9% |
| CRNN + CTC-LM fusion | 15–18% (α=0.3, beam=20) |
| CRNN + STN (new training) | 17–19% |
| **CRNN + STN + CTC-LM fusion** | **13–17%** |

## Cost

- Training: +40-45 min (one full retrain with STN front-end)
- Inference: negligible (~1.5 ms added per batch on GPU)
- Disk: +1.7 MB checkpoint size per epoch
- Parameters: +1.7M (STN localization CNN + FC layers)

## Quick smoke test

```bash
python stn_tps.py   # unit test: builds STN, forward with 2 widths, checks gradients
python model.py     # unit test: builds CRNN variants, confirms forward shapes
```

Both should print all-OK before you commit to a training run.
