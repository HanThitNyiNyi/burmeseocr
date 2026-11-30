"""
post_ocr_model.py

Transformer-S2S Post-OCR corrector for Myanmar text.

Takes a noisy character sequence (CRNN greedy-decode output) and generates
the corrected ground-truth sequence. Standard encoder-decoder transformer
matching the architecture used in the myOCR paper (Aung, Thu, Oo 2024):

    - 4-layer encoder + 4-layer decoder
    - Hidden size 128
    - 4 attention heads
    - Feed-forward dim 512
    - Dropout 0.1
    - Character-level tokenization (we skip the paper's syllable segmentation
      for simplicity — reuses our existing CRNN Vocab)

Vocab:
    indices 0 .. vocab.size-1   = CTC vocab (characters, blank unused here)
    index   vocab.size          = BOS
    index   vocab.size + 1      = EOS
    PAD                          = 0  (reuse blank — never a valid text char)

Usage (as library):
    from post_ocr_model import PostOCRS2S, bos_eos_pad_indices
    bos, eos, pad = bos_eos_pad_indices(vocab.size)
    model = PostOCRS2S(vocab_size=vocab.size + 2, pad_idx=pad)
    loss = model.training_step(src, src_mask, tgt_in, tgt_out)
    generated = model.generate(src, src_mask, bos_idx=bos, eos_idx=eos)
"""

import math
from typing import Optional

import torch
import torch.nn as nn


def bos_eos_pad_indices(crnn_vocab_size: int) -> tuple:
    """Return (bos_idx, eos_idx, pad_idx) for the S2S vocab.

    S2S vocab is crnn_vocab_size + 2 total. BOS and EOS live above the CTC
    range; PAD reuses the CTC blank (idx 0, never produced by any valid text).
    """
    return crnn_vocab_size, crnn_vocab_size + 1, 0


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) *
            (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, L, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]


class PostOCRS2S(nn.Module):
    """Standard Transformer encoder-decoder for character-level correction."""

    def __init__(self, vocab_size: int,
                 pad_idx: int = 0,
                 d_model: int = 128,
                 nhead: int = 4,
                 num_encoder_layers: int = 4,
                 num_decoder_layers: int = 4,
                 dim_feedforward: int = 512,
                 dropout: float = 0.1,
                 max_len: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.d_model = d_model

        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.out_proj = nn.Linear(d_model, vocab_size)

    def _src_key_padding_mask(self, src: torch.Tensor) -> torch.Tensor:
        return src == self.pad_idx    # True where padded

    def _causal_mask(self, size: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(size, size, device=device, dtype=torch.bool), diagonal=1)

    def encode(self, src: torch.Tensor) -> tuple:
        src_pad_mask = self._src_key_padding_mask(src)
        x = self.embed(src) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        memory = self.encoder(x, src_key_padding_mask=src_pad_mask)
        return memory, src_pad_mask

    def decode_step(self, tgt_in: torch.Tensor, memory: torch.Tensor,
                     memory_key_padding_mask: torch.Tensor) -> torch.Tensor:
        tgt_pad_mask = (tgt_in == self.pad_idx)
        causal = self._causal_mask(tgt_in.size(1), tgt_in.device)
        y = self.embed(tgt_in) * math.sqrt(self.d_model)
        y = self.pos_enc(y)
        out = self.decoder(
            y, memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.out_proj(out)                                 # (B, L, V)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        """Teacher-forced forward pass for training.

        Args:
            src:    (B, S) source token indices
            tgt_in: (B, T) target input (BOS + target[:-1])
        Returns:
            logits: (B, T, V)
        """
        memory, mem_pad_mask = self.encode(src)
        logits = self.decode_step(tgt_in, memory, mem_pad_mask)
        return logits

    @torch.no_grad()
    def generate(self, src: torch.Tensor, bos_idx: int, eos_idx: int,
                  max_len: int = 200) -> torch.Tensor:
        """Greedy autoregressive decoding.

        Args:
            src: (B, S) source tokens
        Returns:
            generated: (B, L) decoded tokens including BOS, without stripping EOS
        """
        B = src.size(0)
        device = src.device
        memory, mem_pad_mask = self.encode(src)

        # Start with BOS
        out = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len):
            logits = self.decode_step(out, memory, mem_pad_mask)       # (B, L, V)
            next_tok = logits[:, -1, :].argmax(dim=-1)                   # (B,)
            next_tok = torch.where(finished, torch.full_like(next_tok, self.pad_idx), next_tok)
            out = torch.cat([out, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == eos_idx)
            if finished.all():
                break

        return out


# --------------------------- tokenization helpers ---------------------------

def encode_text(text: str, vocab, bos_idx: int = None, eos_idx: int = None) -> list:
    """Encode text with optional BOS/EOS wrapping. Returns list of token ids."""
    ids = vocab.encode(text)
    if bos_idx is not None:
        ids = [bos_idx] + ids
    if eos_idx is not None:
        ids = ids + [eos_idx]
    return ids


def decode_tokens(ids, vocab, bos_idx: int, eos_idx: int, pad_idx: int = 0) -> str:
    """Decode token ids back to string, stripping BOS/EOS/PAD and stopping at
    the first EOS."""
    out = []
    for t in ids:
        if t == eos_idx:
            break
        if t == bos_idx or t == pad_idx:
            continue
        if 0 <= t < vocab.size:
            ch = vocab.idx_to_char.get(t, "")
            if ch and ch != "<blank>":
                out.append(ch)
    return "".join(out)


# --------------------------- smoke test ---------------------------

if __name__ == "__main__":
    import sys, io
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

    from ocr_data import Vocab
    vocab = Vocab()
    bos, eos, pad = bos_eos_pad_indices(vocab.size)

    model = PostOCRS2S(vocab_size=vocab.size + 2, pad_idx=pad)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PostOCRS2S built. vocab_size={vocab.size + 2}  params={n_params/1e6:.2f}M")
    print(f"  BOS={bos}  EOS={eos}  PAD={pad}")

    # Teacher-forced forward
    B, S, T = 2, 20, 15
    src = torch.randint(1, vocab.size, (B, S))
    tgt_in = torch.randint(1, vocab.size, (B, T))
    logits = model(src, tgt_in)
    print(f"Teacher-forced logits: {tuple(logits.shape)}   expected (2, 15, {vocab.size + 2})")

    # Greedy generate
    gen = model.generate(src, bos_idx=bos, eos_idx=eos, max_len=25)
    print(f"Generated shape: {tuple(gen.shape)}")

    print("Smoke test passed.")
