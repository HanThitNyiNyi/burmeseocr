"""
post_ocr_data.py

Build the (noisy CRNN output -> clean ground truth) parallel corpus used to
train the Post-OCR Transformer-S2S corrector.

Approach:
  For every training image, run the trained CRNN in greedy-decode mode and
  pair its output with the ground-truth label. The result is a corpus of
  CRNN-error-patterns -> corrections, which the seq2seq corrector learns
  to invert.

References:
    Aung, Thu, Oo 2024 — "myOCR: Optical Character Recognition for
    Myanmar language with Post-OCR Error Correction" (iSAI-NLP 2024)
    Section IV.C — Post-OCR Experiments

Output format: JSONL where each line is {"pred": "...", "truth": "..."}

Usage:
    python post_ocr_data.py \
        --crnn-checkpoint ../models/checkpoints_v4_no_stn/crnn_best.pt \
        --out post_ocr_pairs.jsonl \
        --device cuda
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import ConcatDataset, DataLoader

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from ocr_data import (
    AlexbeatsonDataset, BHSDDataset, NRCDataset, MyOCRDataset,
    Vocab, ctc_collate, bhsd_writer_split,
)
from model import CRNN


def build_full_training_pool(include_nrc: bool, include_myocr: bool,
                              alex_limit: int = None) -> ConcatDataset:
    """Concatenate all training streams (no val holdout — we need as many
    error patterns as possible for the corrector)."""
    datasets = []

    alex = AlexbeatsonDataset(limit=alex_limit, augment=False)
    print(f"  alex:  {len(alex)} samples")
    datasets.append(alex)

    train_writers, _ = bhsd_writer_split()
    bhsd = BHSDDataset(include_writers=train_writers, augment=False)
    print(f"  bhsd:  {len(bhsd)} samples")
    datasets.append(bhsd)

    if include_nrc:
        nrc = NRCDataset(augment=False)
        print(f"  nrc:   {len(nrc)} samples")
        datasets.append(nrc)

    if include_myocr:
        myocr = MyOCRDataset(split="train", augment=False)
        print(f"  myocr: {len(myocr)} samples")
        datasets.append(myocr)

    return ConcatDataset(datasets)


@torch.no_grad()
def generate_pairs(crnn: CRNN, dataset, vocab: Vocab,
                   device: str, batch_size: int = 32,
                   max_samples: int = None) -> List[Tuple[str, str]]:
    """Run CRNN greedy decode over dataset; return [(pred, truth), ...].

    Skip samples where pred == truth (no correction signal). Also skip
    samples where pred is empty (CRNN failed hard; no useful training signal).
    """
    def collate(batch):
        return ctc_collate(batch, vocab)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate, num_workers=0)
    crnn.eval()
    crnn.to(device)

    pairs = []
    skipped_identical = 0
    skipped_empty = 0
    t0 = time.time()
    seen = 0

    for images, _targets, _tgt_lens, _inp_lens, raw_labels in loader:
        if max_samples is not None and seen >= max_samples:
            break
        images = images.to(device)
        log_probs = crnn(images)                                # (T, B, V)
        preds = log_probs.argmax(dim=-1).permute(1, 0)           # (B, T)
        for i in range(preds.size(0)):
            decoded = vocab.decode(preds[i].tolist())
            truth = raw_labels[i]
            seen += 1
            if not decoded:
                skipped_empty += 1
                continue
            if decoded == truth:
                skipped_identical += 1
                continue
            pairs.append((decoded, truth))

        if seen % 5000 < batch_size:
            elapsed = time.time() - t0
            print(f"    processed {seen}  kept={len(pairs)}  "
                  f"identical={skipped_identical}  empty={skipped_empty}  "
                  f"elapsed={elapsed:.0f}s")

    print(f"\nDone. Processed {seen} samples, kept {len(pairs)} pairs "
          f"(skipped {skipped_identical} already-correct, {skipped_empty} empty).")
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crnn-checkpoint", required=True,
                        help="Path to trained CRNN .pt (greedy decode source)")
    parser.add_argument("--out", default="post_ocr_pairs.jsonl")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Cap total samples processed (for quick test)")
    parser.add_argument("--no-nrc", action="store_true")
    parser.add_argument("--no-myocr", action="store_true")
    parser.add_argument("--alex-limit", type=int, default=None)
    args = parser.parse_args()

    vocab = Vocab()

    # Auto-detect STN from checkpoint
    ckpt = torch.load(args.crnn_checkpoint, map_location=args.device)
    use_stn = bool(ckpt.get("use_stn", False)) if isinstance(ckpt, dict) else False
    if isinstance(ckpt, dict) and not use_stn and "model_state" in ckpt:
        use_stn = any(k.startswith("stn.") for k in ckpt["model_state"].keys())

    print(f"Loading CRNN  (use_stn={use_stn})...")
    crnn = CRNN(vocab_size=vocab.size, use_stn=use_stn).to(args.device)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    crnn.load_state_dict(state)

    print(f"\nBuilding training pool...")
    dataset = build_full_training_pool(
        include_nrc=not args.no_nrc,
        include_myocr=not args.no_myocr,
        alex_limit=args.alex_limit,
    )
    print(f"Total: {len(dataset)} samples\n")

    print("Running CRNN inference to generate (pred, truth) pairs...")
    pairs = generate_pairs(crnn, dataset, vocab,
                            device=args.device,
                            batch_size=args.batch_size,
                            max_samples=args.max_samples)

    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as f:
        for pred, truth in pairs:
            f.write(json.dumps({"pred": pred, "truth": truth},
                               ensure_ascii=False) + "\n")

    print(f"Wrote {len(pairs)} pairs to {out_path.resolve()}  "
          f"({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
