"""
Training loop for the yayshay CRNN.

Two modes, selected via --mode:
  printed_only  : train on alexbeatson 90/10 (printed Burmese documents only)
  mixed         : train on alexbeatson + BHSD, weighted-sampled 50/50 for
                  balanced printed/handwritten exposure per batch

Reports per-epoch CER on up to 3 validation splits:
  - alexbeatson val      → printed-text health
  - bhsd val (unseen writers) → handwriting generalization  (mixed mode only)
  - Appen receipts (held-out)   → real receipt fitness

Usage:
    # Short sanity run (CPU, ~5 min):
    python train.py --mode mixed --samples 300 --epochs 2 --batch-size 4

    # Full mixed training (recommended, GPU):
    python train.py --mode mixed --epochs 30 --batch-size 32 --device cuda

    # Printed-only baseline (for the paper ablation):
    python train.py --mode printed_only --epochs 30 --batch-size 32 --device cuda

Checkpoints:
    models/checkpoints/crnn_epoch_<N>.pt     per-epoch
    models/checkpoints/crnn_best.pt           best val CER (alexbeatson)
    models/checkpoints/history.json           per-epoch metrics
"""

import argparse
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from config import (
    BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, WEIGHT_DECAY,
    CHECKPOINT_DIR,
)
from ocr_data import (
    AlexbeatsonDataset, AppenLineDataset, Vocab, ctc_collate,
    make_mixed_training_set,
)
from evaluate import evaluate_model
from model import CRNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_indices(n: int, val_frac: float, seed: int = 42):
    rng = random.Random(seed)
    idxs = list(range(n))
    rng.shuffle(idxs)
    n_val = max(1, int(round(n * val_frac)))
    return sorted(idxs[n_val:]), sorted(idxs[:n_val])


def save_checkpoint(path: Path, model, optimizer, epoch: int, val_cer: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "val_cer": val_cer,
        # Architecture flags so evaluate.py can reconstruct the right model
        "use_stn": getattr(model, "use_stn", False),
    }, path)


def train_epoch(model, loader, optimizer, ctc_loss, device, log_every: int = 50) -> float:
    model.train()
    losses, skipped = [], 0
    t0 = time.time()
    for step, (images, targets, target_lengths, input_lengths, _raw) in enumerate(loader):
        images = images.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)
        input_lengths = input_lengths.to(device)

        if not (input_lengths >= target_lengths).all():
            skipped += 1
            continue

        optimizer.zero_grad()
        log_probs = model(images)
        loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
        if torch.isnan(loss) or torch.isinf(loss):
            skipped += 1
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(loss.item())

        if (step + 1) % log_every == 0:
            avg = sum(losses[-log_every:]) / min(log_every, len(losses))
            print(f"    step {step+1:5d}  loss(last {log_every})={avg:7.3f}  "
                  f"skipped={skipped}  elapsed={time.time()-t0:5.0f}s")

    if not losses:
        return float("inf")
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["printed_only", "mixed"], default="mixed",
                        help="printed_only = alexbeatson only; mixed = 50/50 alex+BHSD")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--samples", type=int, default=None,
                        help="Cap alexbeatson samples (for quick runs).")
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--eval-appen-every", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--printed-mix-weight", type=float, default=0.5,
                        help="Target fraction of printed samples per batch (mixed mode only)")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable Albumentations training augmentation (default: enabled)")
    parser.add_argument("--synthetic-root", type=str, default=None,
                        help="Path to synthetic receipts dataset (adds as 3rd training source in mixed mode)")
    parser.add_argument("--synthetic-mix-weight", type=float, default=0.3,
                        help="Target fraction of synthetic samples per batch (only when --synthetic-root given)")
    parser.add_argument("--nrc-mix-weight", type=float, default=0.0,
                        help="Target fraction of NRC handwritten-date samples per batch (0.0 disables). Requires HF_TOKEN env var.")
    parser.add_argument("--myocr-mix-weight", type=float, default=0.0,
                        help="Target fraction of LULab/myOCR printed samples per batch (0.0 disables).")
    parser.add_argument("--appen-mix-weight", type=float, default=0.0,
                        help="Target fraction of Appen receipt train samples per batch (0.0 disables). Only ~42 samples — use low weight (0.05-0.10) to avoid overfit.")
    parser.add_argument("--use-stn", action="store_true",
                        help="Prepend a TPS Spatial Transformer Network to the CRNN "
                             "for learned rectification of distorted text (ASTER-style).")
    parser.add_argument("--stn-control-points", type=int, default=20,
                        help="Number of TPS control points (even, 10-30 typical)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = args.device

    print("=" * 70)
    print(f"yayshay CRNN training — mode={args.mode}")
    print("=" * 70)
    print(f"device={device}  epochs={args.epochs}  batch_size={args.batch_size}")
    print(f"lr={args.learning_rate}  weight_decay={args.weight_decay}  seed={args.seed}")
    print()

    vocab = Vocab()
    print(f"Vocab size: {vocab.size}")

    def collate_fn(batch):
        return ctc_collate(batch, vocab)

    # ---- Build datasets depending on mode ----
    val_sets = {}  # name -> dataset
    sampler = None

    if args.mode == "printed_only":
        print("Loading alexbeatson (printed-only mode, augmented train / clean val)...")
        # Two instances so val doesn't get augmented
        full_train = AlexbeatsonDataset(limit=args.samples, augment=not args.no_augment)
        full_val   = AlexbeatsonDataset(limit=args.samples, augment=False)
        train_idx, val_idx = split_indices(len(full_train), args.val_frac, args.seed)
        train_ds = Subset(full_train, train_idx)
        val_sets["alexbeatson"] = Subset(full_val, val_idx)
        print(f"Train: {len(train_ds)}  Val (alexbeatson): {len(val_sets['alexbeatson'])}")
    else:
        # Rebalance: alex and BHSD share whatever is left after synthetic + NRC + myOCR + Appen
        synth_w = args.synthetic_mix_weight if args.synthetic_root else 0.0
        nrc_w = args.nrc_mix_weight
        myocr_w = args.myocr_mix_weight
        appen_w = args.appen_mix_weight
        remaining = max(0.0, 1.0 - synth_w - nrc_w - myocr_w - appen_w)
        printed_w = args.printed_mix_weight * remaining
        hw_w = (1.0 - args.printed_mix_weight) * remaining
        print(f"Loading mixed training set — printed={printed_w:.2f}  bhsd={hw_w:.2f}  "
              f"synthetic={synth_w:.2f}  nrc={nrc_w:.2f}  myocr={myocr_w:.2f}  appen={appen_w:.2f}")
        train_ds, sampler, val_sets, _ = make_mixed_training_set(
            seed=args.seed,
            val_frac_alex=args.val_frac,
            alex_limit=args.samples,
            printed_mix_weight=printed_w,
            handwritten_mix_weight=hw_w,
            synthetic_mix_weight=synth_w,
            synthetic_root=args.synthetic_root,
            nrc_mix_weight=nrc_w,
            myocr_mix_weight=myocr_w,
            appen_mix_weight=appen_w,
            augment=not args.no_augment,
        )
        print(f"Train (concat): {len(train_ds)}")

        # Add NRC + myOCR val splits (last 500 samples of each) for per-epoch monitoring.
        # These overlap slightly with training data when nrc/myocr mix weights > 0;
        # final scorecard still uses fully held-out eval.
        try:
            from ocr_data import NRCDataset as _NRCDS
            _nrc_full = _NRCDS(augment=False)
            if len(_nrc_full) > 500:
                val_sets["nrc"] = Subset(_nrc_full, list(range(len(_nrc_full) - 500, len(_nrc_full))))
        except Exception as _e:
            print(f"Could not add NRC val split: {_e}")
        try:
            from ocr_data import MyOCRDataset as _MyOCRDS
            _myocr_full = _MyOCRDS(augment=False)
            if len(_myocr_full) > 500:
                val_sets["myocr"] = Subset(_myocr_full, list(range(len(_myocr_full) - 500, len(_myocr_full))))
        except Exception as _e:
            print(f"Could not add myOCR val split: {_e}")

        for k, v in val_sets.items():
            print(f"Val ({k}): {len(v)}")

    appen_test = AppenLineDataset(split="test")
    print(f"Appen test (held-out receipts): {len(appen_test)}")

    train_loader_kwargs = dict(
        batch_size=args.batch_size,
        collate_fn=collate_fn,
        num_workers=0,
    )
    if sampler is not None:
        train_loader = DataLoader(train_ds, sampler=sampler, **train_loader_kwargs)
    else:
        train_loader = DataLoader(train_ds, shuffle=True, **train_loader_kwargs)

    print()
    print(f"Building CRNN  (use_stn={args.use_stn})...")
    model = CRNN(vocab_size=vocab.size,
                 use_stn=args.use_stn,
                 stn_control_points=args.stn_control_points).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params/1e6:.2f}M")

    ctc_loss = torch.nn.CTCLoss(blank=vocab.blank_idx, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(),
                                  lr=args.learning_rate,
                                  weight_decay=args.weight_decay)

    # Cosine LR decay from initial lr down to lr * 0.01 over all epochs.
    # Reduces late-training spikes by shrinking step size as we approach convergence.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.01
    )

    start_epoch = 1
    best_val_cer = float("inf")

    if args.resume:
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_cer = ckpt.get("val_cer", float("inf"))
        print(f"Resumed at epoch {start_epoch}, best_val_cer={best_val_cer:.4f}")

    print()
    history = []

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"=== Epoch {epoch}/{args.epochs} ===")
        t0 = time.time()
        avg_loss = train_epoch(model, train_loader, optimizer, ctc_loss,
                               device=device, log_every=args.log_every)
        t_train = time.time() - t0
        print(f"  train_loss: {avg_loss:.4f}  ({t_train:.0f}s)")

        # Val CERs — all configured splits
        row = {"epoch": epoch, "train_loss": avg_loss, "lr": scheduler.get_last_lr()[0]}
        collected_val_cers = []

        for val_name, val_ds in val_sets.items():
            t_v0 = time.time()
            val_cer, _ = evaluate_model(model, val_ds, vocab, device=device)
            t_v = time.time() - t_v0
            print(f"  val_CER ({val_name}): {val_cer:.4f} ({val_cer*100:.2f}%)  ({t_v:.0f}s)")
            row[f"val_cer_{val_name}"] = val_cer
            collected_val_cers.append(val_cer)

        # Appen test eval (reported, not used for checkpoint selection)
        if epoch % args.eval_appen_every == 0:
            t_a0 = time.time()
            appen_cer, _ = evaluate_model(model, appen_test, vocab, device=device)
            t_a = time.time() - t_a0
            print(f"  val_CER (Appen held-out receipts): {appen_cer:.4f} ({appen_cer*100:.2f}%)  ({t_a:.0f}s)")
            row["val_cer_appen"] = appen_cer

        # Primary metric = MEAN of all val splits (alex + bhsd if mixed mode)
        # This avoids overfitting to one domain.
        primary_val_cer = sum(collected_val_cers) / len(collected_val_cers) if collected_val_cers else float("inf")
        row["val_cer_primary"] = primary_val_cer
        print(f"  val_CER (primary = mean of val splits): {primary_val_cer:.4f} ({primary_val_cer*100:.2f}%)")

        history.append(row)

        # LR scheduler step (per epoch)
        scheduler.step()
        print(f"  lr for next epoch: {scheduler.get_last_lr()[0]:.6f}")

        # Save per-epoch + best
        ckpt_path = CHECKPOINT_DIR / f"crnn_epoch_{epoch:03d}.pt"
        save_checkpoint(ckpt_path, model, optimizer, epoch, primary_val_cer)
        if primary_val_cer < best_val_cer:
            best_val_cer = primary_val_cer
            save_checkpoint(CHECKPOINT_DIR / "crnn_best.pt",
                            model, optimizer, epoch, primary_val_cer)
            print(f"  → new best (primary val CER={primary_val_cer:.4f}), saved crnn_best.pt")

        with (CHECKPOINT_DIR / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print()

    print("=" * 70)
    print("Training complete.")
    print(f"Best val CER (alexbeatson): {best_val_cer:.4f} ({best_val_cer*100:.2f}%)")
    print(f"History saved to: {CHECKPOINT_DIR / 'history.json'}")
    print(f"Best checkpoint:   {CHECKPOINT_DIR / 'crnn_best.pt'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
