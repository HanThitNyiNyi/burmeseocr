# v3 Training on Vast.ai — Appen-mined synthetic + NRC real handwriting

## What changed in v3 (vs v2 which hallucinated at 75% Appen CER)

Six additions attack the two failure modes (hallucination + domain gap):

| Change | File | Effect |
|---|---|---|
| **Beam search** (width 5) with length + repetition penalties | `vg_lc_model.py` | Stops VG-LC generating fluent-but-wrong Burmese |
| **Label smoothing** (0.1) | `train_vg_lc.py` | Reduces decoder overconfidence |
| **EOS token upweighting** (3×) | `train_vg_lc.py` | Model learns to stop at right time |
| **Template-mined synthetic** | `appen_templates.py` + `synthetic_receipts.py` | Real Appen line patterns (vouchers, totals, footers) replace generic made-up vocab |
| **NRC real handwritten glyphs** | `nrc_glyph_extract.py` + `synthetic_receipts.py` | Burmese digits in synthetic lines are composited from real human handwriting crops, not rendered with fonts |
| **NRC direct training stream** | `datasets.py` NRCDataset | 9,661 real handwritten Burmese date strips mixed into every batch |

Expected outcomes:
- CRNN v3: Appen CER from 23.5% → 10–15%
- VG-LC v3: Appen CER from 75% → 10–18%

---

## Vast workflow

### 1. Rent GPU (3090/4090/5070 Ti, ≥16 GB VRAM) on **PyTorch (Vast)** template

### 2. Bootstrap + fonts + HF token

```bash
cd /workspace && \
pip install gdown albumentations openpyxl Pillow datasets huggingface_hub --quiet && \
gdown "https://drive.google.com/uc?id=YOUR_ZIP_ID" -O yayshay.zip && \
unzip -q yayshay.zip && \
cd yayshay_dataset/scripts && \
python download_fonts.py && \
export HF_TOKEN="hf_YOUR_TOKEN"
```

The NRC dataset is **gated** — you must agree to its terms at
https://huggingface.co/datasets/PyaeLinn/myNRC-OCR_Sample-Dataset
and create a Read token at https://huggingface.co/settings/tokens before
anything requiring NRC data will work.

### 3. Build NRC glyph bank (~10 min, CPU)

```bash
python nrc_glyph_extract.py --out /workspace/glyph_bank
```

Expected output at the end:
```
=== Glyph bank complete ===
  Processed: ~8000/9661  (rejected ~1600 due to segmentation mismatch)
  Total crops: ~60000
    myanmar_digit_0       ~5000 crops
    myanmar_digit_1       ~7000 crops
    ...
    dot                  ~15000 crops
```

Spot check with Jupyter — open `/workspace/glyph_bank/myanmar_digit_3/000005.png`
to verify it looks like a handwritten `၃`.

### 4. Generate 30K synthetic lines with Appen templates + real glyphs (~15 min, CPU)

```bash
python synthetic_receipts.py --generate --count 30000 \
    --out /workspace/synthetic_receipts \
    --glyph-bank /workspace/glyph_bank
```

Early output should show:
```
[fonts] printed:     3 files
[glyphs] Loaded ~60000 crops: {'၀': ..., '၁': ..., ...}
[appen] pools: labels_colon=12, labels_space=6, vendors=3, cities=8, footers=3, ...
```

### 5. Retrain CRNN (~30 min on 5070 Ti)

Balance: 40% synthetic + 15% NRC + 27% printed + 18% BHSD (≈ 45% printed-domain
after the printed-mix-weight split):

```bash
python train.py --mode mixed --epochs 40 --batch-size 32 --device cuda \
    --printed-mix-weight 0.6 \
    --synthetic-root /workspace/synthetic_receipts \
    --synthetic-mix-weight 0.4 \
    --nrc-mix-weight 0.15 \
    --log-every 100 2>&1 | tee crnn_v3.log
```

Watch for these lines during startup:
```
[mix] synthetic receipts: 30000 samples
[mix] NRC handwritten dates: 9661 samples
Loading mixed training set — printed=0.27  bhsd=0.18  synthetic=0.40  nrc=0.15
```

Rename the checkpoint directory BEFORE VG-LC training:

```bash
mv ../models/checkpoints ../models/checkpoints_v3_crnn
mkdir -p ../models/checkpoints
```

### 6. Retrain VG-LC with all fixes (~1.5 hrs)

```bash
python train_vg_lc.py \
    --crnn-checkpoint ../models/checkpoints_v3_crnn/crnn_best.pt \
    --mode mixed --epochs 30 --batch-size 16 --device cuda \
    --printed-mix-weight 0.6 \
    --synthetic-root /workspace/synthetic_receipts \
    --synthetic-mix-weight 0.4 \
    --nrc-mix-weight 0.15 \
    --label-smoothing 0.1 \
    --eos-weight 3.0 \
    --log-every 50 2>&1 | tee vg_lc_v3.log
```

Val uses beam-search (width 3) automatically so `val_CER` reflects real
inference behaviour. Watch for hallucination control: beam val CER should
be lower than greedy val CER.

### 7. Evaluate on Appen receipts

```bash
# CRNN alone (baseline)
python evaluate.py \
    --checkpoint ../models/checkpoints_v3_crnn/crnn_best.pt \
    --split appen_test --max-samples 20 --device cuda

# VG-LC with beam search (default)
python evaluate_vg_lc.py \
    --crnn-checkpoint ../models/checkpoints_v3_crnn/crnn_best.pt \
    --vg-lc-checkpoint ../models/vg_lc_checkpoints/vg_lc_best.pt \
    --split appen_test --max-samples 20 --device cuda

# VG-LC with greedy (for comparison — should be worse)
python evaluate_vg_lc.py \
    --crnn-checkpoint ../models/checkpoints_v3_crnn/crnn_best.pt \
    --vg-lc-checkpoint ../models/vg_lc_checkpoints/vg_lc_best.pt \
    --split appen_test --max-samples 20 --device cuda \
    --beam-width 1
```

### 8. Download results

```bash
cd /workspace/yayshay_dataset/scripts
tar czf results_v3.tar.gz \
    ../models/checkpoints_v3_crnn/crnn_best.pt \
    ../models/checkpoints_v3_crnn/history.json \
    ../models/vg_lc_checkpoints/vg_lc_best.pt \
    ../models/vg_lc_checkpoints/history.json \
    crnn_v3.log vg_lc_v3.log
```

Download via Jupyter file browser.

---

## Expected timing + cost (3090 @ ~$0.25/hr)

| Step | Time | Cost |
|---|---|---|
| Setup + bootstrap | 5 min | ~$0.02 |
| Fonts | 1 min | ~$0.00 |
| NRC glyph extraction | 10 min CPU | ~$0.04 |
| Generate 30K synthetic | 15 min CPU | ~$0.06 |
| CRNN training (40 ep) | 30 min | ~$0.13 |
| VG-LC training (30 ep) | 1.5 hr | ~$0.38 |
| Evaluation + bundle | 5 min | ~$0.02 |
| **Total** | **~2.75 hrs** | **~$0.65** |

---

## Troubleshooting

### `NRCDataset requires HF_TOKEN env var`
`export HF_TOKEN="hf_..."` before invoking any training command. The token
must have agreed to the NRC dataset's gated-access terms first.

### Glyph bank empty after extraction
Check `/workspace/glyph_bank/index.json`. If all counts are 0, the
segmentation thresholds in `find_regions()` are too strict for the actual
NRC image contrast. Try lowering `min_ink` from 2 to 1.

### Disk fills during VG-LC training
Per-epoch checkpoints are ~390 MB × 30 epochs. Clear mid-run:
```bash
cd /workspace/yayshay_dataset/models/vg_lc_checkpoints
ls *.pt | grep -v "best.pt" | head -n -5 | xargs rm -v 2>/dev/null
```

### VG-LC still hallucinates
Try harder beam + repetition penalty:
```bash
python evaluate_vg_lc.py ... --beam-width 10 --repetition-penalty 1.5
```
If still bad, ship CRNN alone and report VG-LC as a negative result.

---

## What to send back

1. `results_v3.tar.gz` (both `history.json`s + both `*_best.pt`s + both `.log`s)
2. The three CER numbers from Step 7 (CRNN alone / VG-LC beam / VG-LC greedy)
3. First 10 predictions from each eval showing truth vs pred
