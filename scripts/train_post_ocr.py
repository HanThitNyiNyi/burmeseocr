"""
train_post_ocr.py

Train the Post-OCR Transformer-S2S corrector.

Takes a JSONL of (pred, truth) pairs (built by post_ocr_data.py), splits off
a small validation set, and trains with teacher-forced cross-entropy loss.

Reports validation CER each epoch and saves the best-val-CER checkpoint.
Early stopping after `--patience` epochs without improvement.

Usage:
    python train_post_ocr.py \
        --pairs post_ocr_pairs.jsonl \
        --epochs 30 --batch-size 64 --device cuda \
        --out ../models/post_ocr_corrector/
"""

import argparse
import io
import json
import random
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from ocr_data import Vocab
from post_ocr_model import PostOCRS2S, bos_eos_pad_indices, decode_tokens
from syllable_tokenizer import SyllableVocab


# --------------------------- data ---------------------------

class PostOCRDataset(Dataset):
    """Loads (pred, truth) pairs from JSONL and tokenizes via a vocab.

    The vocab is either a char-level ocr_data.Vocab (adjusted with BOS/EOS
    indices above size), or a syllable_tokenizer.SyllableVocab that already
    includes BOS/EOS/PAD/UNK internally. The constructor takes bos/eos/pad
    explicitly to keep both paths uniform.
    """

    def __init__(self, pairs: List[dict], vocab,
                 bos_idx: int, eos_idx: int, max_len: int = 180):
        self.pairs = pairs
        self.vocab = vocab
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        p = self.pairs[idx]
        src = self.vocab.encode(p["pred"])[: self.max_len]
        tgt = self.vocab.encode(p["truth"])[: self.max_len]
        return {
            "src": src,                              # list of ids (no BOS/EOS)
            "tgt_in":  [self.bos_idx] + tgt,         # BOS + target
            "tgt_out": tgt + [self.eos_idx],          # target + EOS
            "truth": p["truth"],
            "pred_raw": p["pred"],
        }


def collate(batch: list, pad_idx: int) -> dict:
    """Left-aligned padding to max length within batch."""
    def pad(seqs, max_l):
        out = torch.full((len(seqs), max_l), pad_idx, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return out

    max_src = max(len(b["src"]) for b in batch)
    max_tgt = max(len(b["tgt_in"]) for b in batch)
    src = pad([b["src"] for b in batch], max_src)
    tgt_in = pad([b["tgt_in"] for b in batch], max_tgt)
    tgt_out = pad([b["tgt_out"] for b in batch], max_tgt)
    return {
        "src": src, "tgt_in": tgt_in, "tgt_out": tgt_out,
        "truths": [b["truth"] for b in batch],
        "preds_raw": [b["pred_raw"] for b in batch],
    }


# --------------------------- CER ---------------------------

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


def cer(preds: list, truths: list) -> float:
    edits, chars = 0, 0
    for p, t in zip(preds, truths):
        edits += levenshtein(p, t)
        chars += len(t)
    return edits / chars if chars else 0.0


# --------------------------- train/val ---------------------------

def train_epoch(model, loader, optimizer, ce_loss, device,
                log_every: int = 100) -> float:
    model.train()
    losses = []
    t0 = time.time()
    for step, batch in enumerate(loader):
        src = batch["src"].to(device)
        tgt_in = batch["tgt_in"].to(device)
        tgt_out = batch["tgt_out"].to(device)

        logits = model(src, tgt_in)                               # (B, L, V)
        loss = ce_loss(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        if torch.isnan(loss) or torch.isinf(loss):
            continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())

        if (step + 1) % log_every == 0:
            avg = sum(losses[-log_every:]) / min(log_every, len(losses))
            print(f"    step {step+1:5d}  loss(last {log_every})={avg:6.3f}  "
                  f"elapsed={time.time() - t0:5.0f}s")

    return sum(losses) / len(losses) if losses else float("inf")


def _decode_s2s(ids, vocab, bos_idx, eos_idx, pad_idx) -> str:
    """Decode S2S output ids for either char or syllable vocab."""
    if isinstance(vocab, SyllableVocab):
        return vocab.decode(ids)
    return decode_tokens(ids, vocab, bos_idx, eos_idx, pad_idx)


@torch.no_grad()
def eval_cer(model, loader, vocab, bos_idx, eos_idx, pad_idx, device,
              max_samples: int = 500, max_gen_len: int = 180) -> tuple:
    """Return (val_CER of corrector output, baseline_CER of raw CRNN preds)."""
    model.eval()
    all_preds, all_truths, all_raw = [], [], []
    seen = 0
    for batch in loader:
        if seen >= max_samples:
            break
        src = batch["src"].to(device)
        gen = model.generate(src, bos_idx=bos_idx, eos_idx=eos_idx,
                              max_len=max_gen_len)
        for i in range(gen.size(0)):
            if seen >= max_samples:
                break
            decoded = _decode_s2s(gen[i].tolist(), vocab, bos_idx, eos_idx, pad_idx)
            all_preds.append(decoded)
            all_truths.append(batch["truths"][i])
            all_raw.append(batch["preds_raw"][i])
            seen += 1

    corrected = cer(all_preds, all_truths)
    baseline = cer(all_raw, all_truths)
    return corrected, baseline, list(zip(all_raw[:5], all_preds[:5], all_truths[:5]))


# --------------------------- main ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True, help="JSONL from post_ocr_data.py")
    parser.add_argument("--out", type=str, default="../models/post_ocr_corrector")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--val-max-samples", type=int, default=500)
    parser.add_argument("--max-seq-len", type=int, default=180)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5,
                        help="Epochs without val CER improvement before stopping")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--tokenize", choices=["char", "syllable"], default="char",
                        help="char = our existing char-level Vocab (178 tokens). "
                             "syllable = sylbreak-based syllable vocab (built from the pairs; "
                             "matches the myOCR paper's Post-OCR correction tokenization).")
    parser.add_argument("--syllable-vocab", type=str, default=None,
                        help="Path to syllable_vocab.json (required if --tokenize syllable). "
                             "Build with build_syllable_vocab.py first.")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Resolve vocab + special-token indices based on tokenization mode
    if args.tokenize == "syllable":
        if not args.syllable_vocab:
            sys.exit("--tokenize syllable requires --syllable-vocab path")
        vocab = SyllableVocab.load(args.syllable_vocab)
        bos, eos, pad = vocab.bos_idx, vocab.eos_idx, vocab.PAD_IDX
        model_vocab_size = vocab.size
        print(f"[syllable] Vocab: size={vocab.size}  "
              f"BOS={bos}  EOS={eos}  PAD={pad}  UNK={vocab.unk_idx}")
    else:
        vocab = Vocab()
        bos, eos, pad = bos_eos_pad_indices(vocab.size)
        model_vocab_size = vocab.size + 2
        print(f"[char] Vocab: size={vocab.size}  BOS={bos}  EOS={eos}  PAD={pad}")

    # Load pairs
    print(f"Loading pairs from {args.pairs}")
    pairs = []
    with open(args.pairs, encoding="utf-8") as f:
        for line in f:
            pairs.append(json.loads(line))
    print(f"  {len(pairs)} pairs")

    # Train/val split
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_val = max(50, int(len(pairs) * args.val_frac))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]
    print(f"  train={len(train_pairs)}  val={len(val_pairs)}")

    train_ds = PostOCRDataset(train_pairs, vocab, bos, eos, max_len=args.max_seq_len)
    val_ds   = PostOCRDataset(val_pairs,   vocab, bos, eos, max_len=args.max_seq_len)

    collate_fn = lambda b: collate(b, pad_idx=pad)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               collate_fn=collate_fn, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=0)

    # Model
    model = PostOCRS2S(vocab_size=model_vocab_size, pad_idx=pad).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PostOCRS2S params: {n_params / 1e6:.2f}M  (vocab_size={model_vocab_size})")

    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=args.learning_rate,
                                   weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.01,
    )
    ce_loss = nn.CrossEntropyLoss(ignore_index=pad, label_smoothing=args.label_smoothing)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_val_cer = float("inf")
    epochs_since_improve = 0

    for epoch in range(1, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===")
        avg_loss = train_epoch(model, train_loader, optimizer, ce_loss,
                                args.device, log_every=args.log_every)

        corrected_cer, baseline_cer, examples = eval_cer(
            model, val_loader, vocab, bos, eos, pad,
            device=args.device, max_samples=args.val_max_samples,
        )
        delta = baseline_cer - corrected_cer
        lr = scheduler.get_last_lr()[0]
        print(f"  train_loss: {avg_loss:.4f}")
        print(f"  val_CER (raw CRNN):     {baseline_cer:.4f}  ({baseline_cer*100:.2f}%)")
        print(f"  val_CER (post-corrected): {corrected_cer:.4f}  ({corrected_cer*100:.2f}%)")
        print(f"  Δ (improvement):        {delta*100:+.2f} pts")
        print(f"  Example corrections (raw -> corrected || truth):")
        for raw, pred, truth in examples[:3]:
            print(f"    raw:  {raw[:60]!r}")
            print(f"    pred: {pred[:60]!r}")
            print(f"    tru:  {truth[:60]!r}")
            print()

        row = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_cer_raw": baseline_cer,
            "val_cer_corrected": corrected_cer,
            "delta_pts": delta,
            "lr": lr,
        }
        history.append(row)
        scheduler.step()

        # Save
        ckpt = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "val_cer_corrected": corrected_cer,
        }
        torch.save(ckpt, out_dir / f"post_ocr_epoch_{epoch:03d}.pt")

        if corrected_cer < best_val_cer:
            best_val_cer = corrected_cer
            torch.save(ckpt, out_dir / "post_ocr_best.pt")
            print(f"  → new best (val CER={corrected_cer:.4f}), saved post_ocr_best.pt")
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            print(f"  (no improvement for {epochs_since_improve} epochs)")

        with (out_dir / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        if epochs_since_improve >= args.patience:
            print(f"\nEarly stopping triggered after {epochs_since_improve} epochs without improvement.")
            break

    print(f"\nTraining complete. Best val CER (corrected): {best_val_cer:.4f}")


if __name__ == "__main__":
    main()
