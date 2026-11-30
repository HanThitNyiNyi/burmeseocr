"""
Training loop for VG-LC (Vision-Grounded Lattice Correction).

VG-LC trains on (image, lattice_from_frozen_CRNN, ground_truth_text) triples.
Loss: teacher-forced cross-entropy on next-token prediction (not CTC — that was
the base CRNN's loss).

Usage:
    # Quick CPU smoke test (small dataset, 1 epoch)
    python train_vg_lc.py \
        --crnn-checkpoint ../models/checkpoints/crnn_best.pt \
        --samples 200 --epochs 1 --batch-size 4 --device cpu --log-every 20

    # Full training on Colab GPU
    python train_vg_lc.py \
        --crnn-checkpoint ../models/checkpoints_printed_only_v2/crnn_best.pt \
        --mode printed_only --epochs 30 --batch-size 16 --device cuda \
        --log-every 50

The frozen CRNN runs in forward-only mode (no grad). Only VG-LC weights update.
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

from config import CHECKPOINT_DIR, LEARNING_RATE, WEIGHT_DECAY
from ocr_data import (
    AlexbeatsonDataset, AppenLineDataset, Vocab,
    make_mixed_training_set,
)
from model import CRNN
from vg_lc_model import VGLC, bos_eos_indices
from vg_lc_data import vg_lc_collate, compute_crnn_lattices, PAD_IDX


# ---------- utilities ----------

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


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def cer(preds, truths) -> float:
    total_edits, total_chars = 0, 0
    for p, t in zip(preds, truths):
        total_edits += levenshtein(p, t)
        total_chars += len(t)
    return total_edits / total_chars if total_chars else 0.0


def decode_generated_tokens(tokens, vocab, bos_idx, eos_idx) -> str:
    """Convert a list of integer tokens to a string, stripping BOS/EOS/PAD."""
    out = []
    for t in tokens:
        if t == eos_idx:
            break
        if t == bos_idx or t < 0 or t >= vocab.size:
            continue
        ch = vocab.idx_to_char.get(t, "")
        if ch == "<blank>":
            continue
        out.append(ch)
    return "".join(out)


# ---------- eval ----------

@torch.no_grad()
def eval_vg_lc(vg_lc, crnn, dataset, vocab, bos_idx, eos_idx,
               device, batch_size=8, max_gen_len=160,
               beam_width=3, length_penalty=0.7,
               repetition_penalty=1.3) -> float:
    """Run VG-LC on a dataset and return CER.

    Uses beam search (width 3) with length + repetition penalties by default.
    This matches how we evaluate at inference time, so val CER reflects
    actual production decoding behaviour.
    """
    def collate(batch):
        return vg_lc_collate(batch, vocab, bos_idx, eos_idx)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate, num_workers=0)

    vg_lc.eval()
    crnn.eval()
    all_preds, all_truths = [], []

    for images, _dec_in, _dec_tgt, raw_labels in loader:
        images = images.to(device)
        lattices = compute_crnn_lattices(crnn, images, device=device)
        generated = vg_lc.generate(images, lattices,
                                    bos_idx=bos_idx, eos_idx=eos_idx,
                                    max_len=max_gen_len,
                                    beam_width=beam_width,
                                    length_penalty=length_penalty,
                                    repetition_penalty=repetition_penalty)
        for i in range(generated.size(0)):
            tokens = generated[i].tolist()
            pred = decode_generated_tokens(tokens, vocab, bos_idx, eos_idx)
            all_preds.append(pred)
            all_truths.append(raw_labels[i])

    return cer(all_preds, all_truths)


# ---------- train ----------

def train_epoch(vg_lc, crnn, loader, optimizer, ce_loss, device,
                log_every: int = 50):
    vg_lc.train()
    crnn.eval()
    losses = []
    t0 = time.time()

    for step, (images, dec_in, dec_tgt, _raw) in enumerate(loader):
        images = images.to(device)
        dec_in = dec_in.to(device)
        dec_tgt = dec_tgt.to(device)

        # Frozen CRNN forward (no grad)
        with torch.no_grad():
            lattices = compute_crnn_lattices(crnn, images, device=device)

        # VG-LC forward
        logits = vg_lc(images, lattices, dec_in)
        # logits: (B, L, V)  dec_tgt: (B, L)
        loss = ce_loss(logits.reshape(-1, logits.size(-1)), dec_tgt.reshape(-1))
        if torch.isnan(loss) or torch.isinf(loss):
            continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vg_lc.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())

        if (step + 1) % log_every == 0:
            avg = sum(losses[-log_every:]) / min(log_every, len(losses))
            print(f"    step {step+1:5d}  loss(last {log_every})={avg:7.3f}  "
                  f"elapsed={time.time()-t0:5.0f}s")

    return sum(losses) / len(losses) if losses else float("inf")


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crnn-checkpoint", type=str, required=True,
                        help="Path to the trained CRNN .pt file (frozen, used for lattice gen)")
    parser.add_argument("--mode", choices=["printed_only", "mixed"], default="mixed")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4,
                        help="Lower than CRNN LR since VG-LC is a bigger transformer")
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-appen-every", type=int, default=1)
    parser.add_argument("--printed-mix-weight", type=float, default=0.6)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--synthetic-root", type=str, default=None,
                        help="Path to synthetic receipts dataset (adds as 3rd training source in mixed mode)")
    parser.add_argument("--synthetic-mix-weight", type=float, default=0.4,
                        help="Target fraction of synthetic samples per batch (only when --synthetic-root given)")
    parser.add_argument("--nrc-mix-weight", type=float, default=0.0,
                        help="Target fraction of NRC handwritten-date samples per batch (0.0 disables). Requires HF_TOKEN.")
    # Anti-hallucination loss tuning
    parser.add_argument("--label-smoothing", type=float, default=0.1,
                        help="Label smoothing for CE loss (0.0-0.2 typical). Reduces overconfidence.")
    parser.add_argument("--eos-weight", type=float, default=3.0,
                        help="Upweight EOS token in CE loss. Helps model learn when to stop.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = args.device

    print("=" * 70)
    print(f"VG-LC training — mode={args.mode}")
    print("=" * 70)
    print(f"device={device}  epochs={args.epochs}  batch_size={args.batch_size}")
    print(f"lr={args.learning_rate}  weight_decay={args.weight_decay}  seed={args.seed}")
    print(f"CRNN checkpoint: {args.crnn_checkpoint}")
    print()

    vocab = Vocab()
    bos_idx, eos_idx = bos_eos_indices(vocab.size)
    print(f"Vocab size (CRNN): {vocab.size}   VG-LC vocab: {vocab.size + 2}   BOS={bos_idx}  EOS={eos_idx}")

    # ---- Load frozen CRNN ----
    print("Loading frozen CRNN...")
    crnn = CRNN(vocab_size=vocab.size).to(device)
    ckpt = torch.load(args.crnn_checkpoint, map_location=device)
    state = ckpt.get("model_state", ckpt)
    crnn.load_state_dict(state)
    for p in crnn.parameters():
        p.requires_grad = False
    crnn.eval()
    print(f"CRNN loaded (frozen).")

    # ---- Build VG-LC ----
    vg_lc = VGLC(crnn_vocab_size=vocab.size).to(device)
    n_params = sum(p.numel() for p in vg_lc.parameters())
    print(f"VG-LC params: {n_params/1e6:.2f}M")

    # ---- Datasets ----
    val_sets = {}
    sampler = None

    if args.mode == "printed_only":
        print("Loading alexbeatson (printed-only)...")
        full_train = AlexbeatsonDataset(limit=args.samples, augment=not args.no_augment)
        full_val = AlexbeatsonDataset(limit=args.samples, augment=False)
        train_idx, val_idx = split_indices(len(full_train), args.val_frac, args.seed)
        train_ds = Subset(full_train, train_idx)
        val_sets["alexbeatson"] = Subset(full_val, val_idx)
    else:
        synth_w = args.synthetic_mix_weight if args.synthetic_root else 0.0
        nrc_w = args.nrc_mix_weight
        remaining = max(0.0, 1.0 - synth_w - nrc_w)
        printed_w = args.printed_mix_weight * remaining
        hw_w = (1.0 - args.printed_mix_weight) * remaining
        print(f"Loading mixed training set — printed={printed_w:.2f}  bhsd={hw_w:.2f}  "
              f"synthetic={synth_w:.2f}  nrc={nrc_w:.2f}")
        train_ds, sampler, val_sets, _ = make_mixed_training_set(
            seed=args.seed,
            val_frac_alex=args.val_frac,
            alex_limit=args.samples,
            printed_mix_weight=printed_w,
            handwritten_mix_weight=hw_w,
            synthetic_mix_weight=synth_w,
            synthetic_root=args.synthetic_root,
            nrc_mix_weight=nrc_w,
            augment=not args.no_augment,
        )

    appen_test = AppenLineDataset(split="test")
    print(f"Train size: {len(train_ds)}")
    for k, v in val_sets.items():
        print(f"Val ({k}): {len(v)}")
    print(f"Appen test: {len(appen_test)}")

    def collate(batch):
        return vg_lc_collate(batch, vocab, bos_idx, eos_idx)

    loader_kwargs = dict(batch_size=args.batch_size, collate_fn=collate, num_workers=0)
    if sampler is not None:
        train_loader = DataLoader(train_ds, sampler=sampler, **loader_kwargs)
    else:
        train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)

    # ---- Optimizer + scheduler ----
    optimizer = torch.optim.AdamW(vg_lc.parameters(), lr=args.learning_rate,
                                   weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.01
    )

    # Loss with label smoothing (reduces overconfidence → helps hallucination)
    # and higher weight for EOS token (helps model learn WHEN to stop)
    eos_weight = args.eos_weight
    class_weights = torch.ones(vg_lc.vocab_size, device=device)
    class_weights[eos_idx] = eos_weight
    ce_loss = torch.nn.CrossEntropyLoss(
        ignore_index=PAD_IDX,
        label_smoothing=args.label_smoothing,
        weight=class_weights,
    )
    print(f"Loss: CE with label_smoothing={args.label_smoothing}, eos_weight={eos_weight}")

    best_val_cer = float("inf")
    history = []
    # Put VG-LC checkpoints in a separate folder so we don't overwrite CRNN ones.
    vg_lc_ckpt_dir = CHECKPOINT_DIR.parent / "vg_lc_checkpoints"
    vg_lc_ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"VG-LC checkpoints go to: {vg_lc_ckpt_dir}")
    print()

    for epoch in range(1, args.epochs + 1):
        print(f"=== Epoch {epoch}/{args.epochs} ===")
        t0 = time.time()
        avg_loss = train_epoch(vg_lc, crnn, train_loader, optimizer, ce_loss,
                               device=device, log_every=args.log_every)
        t_train = time.time() - t0
        print(f"  train_loss: {avg_loss:.4f}  ({t_train:.0f}s)")

        # Validation CERs
        row = {"epoch": epoch, "train_loss": avg_loss, "lr": scheduler.get_last_lr()[0]}
        collected = []
        for val_name, val_ds in val_sets.items():
            t_v0 = time.time()
            val_cer = eval_vg_lc(vg_lc, crnn, val_ds, vocab, bos_idx, eos_idx,
                                  device=device, batch_size=args.batch_size)
            t_v = time.time() - t_v0
            print(f"  val_CER ({val_name}): {val_cer:.4f} ({val_cer*100:.2f}%)  ({t_v:.0f}s)")
            row[f"val_cer_{val_name}"] = val_cer
            collected.append(val_cer)

        if epoch % args.eval_appen_every == 0:
            t_a0 = time.time()
            appen_cer = eval_vg_lc(vg_lc, crnn, appen_test, vocab, bos_idx, eos_idx,
                                    device=device, batch_size=args.batch_size)
            t_a = time.time() - t_a0
            print(f"  val_CER (Appen held-out receipts): {appen_cer:.4f} ({appen_cer*100:.2f}%)  ({t_a:.0f}s)")
            row["val_cer_appen"] = appen_cer

        primary = sum(collected) / len(collected) if collected else float("inf")
        row["val_cer_primary"] = primary
        print(f"  val_CER (primary = mean of val splits): {primary:.4f} ({primary*100:.2f}%)")

        history.append(row)
        scheduler.step()
        print(f"  lr for next epoch: {scheduler.get_last_lr()[0]:.6f}")

        # Save checkpoints
        ckpt_path = vg_lc_ckpt_dir / f"vg_lc_epoch_{epoch:03d}.pt"
        torch.save({
            "model_state": vg_lc.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "val_cer": primary,
        }, ckpt_path)
        if primary < best_val_cer:
            best_val_cer = primary
            torch.save({
                "model_state": vg_lc.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "val_cer": primary,
            }, vg_lc_ckpt_dir / "vg_lc_best.pt")
            print(f"  → new best (primary val CER={primary:.4f}), saved vg_lc_best.pt")

        with (vg_lc_ckpt_dir / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print()

    print("=" * 70)
    print("VG-LC training complete.")
    print(f"Best val CER: {best_val_cer:.4f} ({best_val_cer*100:.2f}%)")
    print(f"Best checkpoint: {vg_lc_ckpt_dir / 'vg_lc_best.pt'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
