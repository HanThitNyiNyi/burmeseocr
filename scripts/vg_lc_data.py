"""
Data pipeline for VG-LC training.

Strategy:
  - Reuse existing datasets (AlexbeatsonDataset, BHSDDataset, AppenLineDataset)
    that each return (image_np, label_str).
  - This file provides a collate function that:
      1. pads images to the batch's max width (and to a multiple of 8 so
         VisionEncoder patches divide evenly)
      2. encodes label text → target token sequence with BOS and EOS
      3. produces teacher-forcing (decoder_input, decoder_target) pair
  - Lattices are NOT precomputed here. The train loop runs the frozen CRNN
    forward to produce lattices on the fly. Simpler than caching, and avoids
    staleness when the CRNN gets upgraded.

Token sequence for a label "abc" (c1=a, c2=b, c3=c):
    decoder_input  = [BOS, c1, c2, c3]       ← fed to the decoder
    decoder_target = [c1,  c2, c3, EOS]      ← what the decoder should predict
    Shifted by one — standard teacher forcing.
"""

import io
import sys
import unicodedata
from typing import List, Tuple

import numpy as np
import torch

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from ocr_data import Vocab, pad_to_width

# Special-token convention (must match vg_lc_model.py):
PAD_IDX = -100     # sentinel for CE loss ignore_index on padded target positions
# BOS and EOS are computed from vocab size at runtime (vocab.size + 0 and +1)


def encode_label_with_bos_eos(text: str, vocab: Vocab, bos_idx: int, eos_idx: int) -> List[int]:
    """Convert label string → int token list, with BOS at start and EOS at end.

    Returns  [BOS, c1, c2, ..., cN, EOS]
    """
    text = unicodedata.normalize("NFC", text).replace("​", "").replace("‌", "")
    core = [vocab.char_to_idx[c] for c in text if c in vocab.char_to_idx]
    return [bos_idx] + core + [eos_idx]


def vg_lc_collate(batch: List[Tuple[np.ndarray, str]],
                  vocab: Vocab,
                  bos_idx: int,
                  eos_idx: int,
                  max_width: int = 1024,
                  patch_size: int = 8):
    """Pack a batch for VG-LC training.

    Shapes returned:
      images:         (B, 1, 32, W_pad)     W_pad is a multiple of patch_size
      decoder_input:  (B, L_pad-1)          BOS-prefixed targets (shift right)
      decoder_target: (B, L_pad-1)          targets shifted left; padded to L_pad-1
                                             with PAD_IDX (= -100) so CE loss ignores
      raw_labels:     list[str]              for logging/debug

    Why L_pad-1 and not L_pad:
      We build the full token sequence [BOS, c1, ..., cN, EOS] of length L_pad.
      Decoder input is the sequence without the final EOS: length L_pad - 1.
      Decoder target is the sequence without the leading BOS: length L_pad - 1.
    """
    if not batch:
        raise ValueError("Empty batch")

    # Width: round up to multiple of patch_size (8) AND of CRNN stride (4).
    # LCM(8, 4) = 8, so rounding to 8 covers both.
    widths = [img.shape[1] for img, _ in batch]
    W_pad = min(max(widths), max_width)
    rem = W_pad % patch_size
    if rem != 0:
        W_pad += patch_size - rem

    # Build images
    images = np.stack([pad_to_width(img, W_pad).astype(np.float32) / 255.0
                       for img, _ in batch])
    images_t = torch.tensor(images, dtype=torch.float32).unsqueeze(1)   # (B, 1, 32, W_pad)

    # Build token sequences
    raw_labels = [label for _, label in batch]
    token_seqs = [encode_label_with_bos_eos(lbl, vocab, bos_idx, eos_idx) for lbl in raw_labels]

    # Pad token sequences to batch max length
    max_len = max(len(s) for s in token_seqs)
    # We'll produce L_pad-1 for both input and target
    decoder_input = torch.full((len(batch), max_len - 1), PAD_IDX, dtype=torch.long)
    decoder_target = torch.full((len(batch), max_len - 1), PAD_IDX, dtype=torch.long)

    for i, seq in enumerate(token_seqs):
        # Example seq = [BOS, c1, c2, EOS]  (length 4)
        # decoder_input  = [BOS, c1, c2]    (length 3)
        # decoder_target = [c1,  c2, EOS]   (length 3)
        inp = seq[:-1]
        tgt = seq[1:]
        L = len(inp)
        decoder_input[i, :L] = torch.tensor(inp, dtype=torch.long)
        decoder_target[i, :L] = torch.tensor(tgt, dtype=torch.long)
        # Beyond L, both stay at PAD_IDX (-100)
        # BUT decoder_input can't have -100 (it'd crash Embedding lookup).
        # So replace PAD_IDX in input with 0 (any valid index; it won't be scored):
        decoder_input[i, L:] = 0   # dummy valid index

    return images_t, decoder_input, decoder_target, raw_labels


def compute_crnn_lattices(crnn_model, images: torch.Tensor,
                           device: str = "cpu") -> torch.Tensor:
    """Run the frozen CRNN on a batch of images → softmax lattice.

    crnn_model forward returns log_probs of shape (T, B, V).
    We transpose to (B, T, V) and exp to get probabilities.
    """
    crnn_model.eval()
    with torch.no_grad():
        log_probs = crnn_model(images.to(device))         # (T, B, V)
        lattices = log_probs.exp().permute(1, 0, 2)        # (B, T, V) probabilities
    return lattices


# --------------------------- CLI sanity check ---------------------------

if __name__ == "__main__":
    from ocr_data import AlexbeatsonDataset
    from model import CRNN
    from vg_lc_model import VGLC, bos_eos_indices

    print("VG-LC data pipeline smoke test...")

    vocab = Vocab()
    bos_idx, eos_idx = bos_eos_indices(vocab.size)
    print(f"vocab.size = {vocab.size}   BOS={bos_idx}   EOS={eos_idx}")

    # Load CRNN (random init here — just testing shapes)
    crnn = CRNN(vocab_size=vocab.size)

    # Load 4 samples from alexbeatson
    ds = AlexbeatsonDataset(limit=20)
    batch = [ds[i] for i in range(4)]

    images, dec_in, dec_tgt, raw = vg_lc_collate(batch, vocab, bos_idx, eos_idx)
    print(f"images shape:        {tuple(images.shape)}")
    print(f"decoder_input shape: {tuple(dec_in.shape)}")
    print(f"decoder_target shape:{tuple(dec_tgt.shape)}")

    # Compute lattices via (random-init) CRNN
    lattices = compute_crnn_lattices(crnn, images, device="cpu")
    print(f"lattices shape:      {tuple(lattices.shape)}  (expected (B, W/4, {vocab.size}))")

    # Build VG-LC and do a forward pass
    vg_lc = VGLC(crnn_vocab_size=vocab.size)
    logits = vg_lc(images, lattices, dec_in)
    print(f"VG-LC logits shape:  {tuple(logits.shape)}")

    # Compute CE loss
    ce = torch.nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    # Flatten for CE: (B*L, V) vs (B*L,)
    loss = ce(logits.reshape(-1, logits.size(-1)), dec_tgt.reshape(-1))
    print(f"CE loss: {loss.item():.4f}")

    print("\nOK.")
