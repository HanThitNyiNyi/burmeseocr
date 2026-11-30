"""
VG-LC (Vision-Grounded Lattice Correction) architecture.

A transformer decoder that corrects CRNN output by cross-attending to BOTH:
  - The CRNN's full probability lattice (preserves uncertainty, not just argmax)
  - The original image patches (visual evidence for ambiguous positions)

Input to the full system:
  images   : (B, 1, 32, W)        preprocessed line strip
  lattices : (B, T_lat, V)         CRNN softmax output — T_lat = W / 4, V = 178
  tgt_tokens: (B, L)                teacher-forcing input (BOS prefixed)

Output:
  logits   : (B, L, V_out)         where V_out = 180 (vocab + BOS + EOS)

Novelty vs. standard TrOCR:
  - TrOCR attends to image patches only
  - We attend to BOTH the CRNN's probability lattice AND image patches
  - The lattice stream preserves CRNN uncertainty that argmax discards
"""

import io
import math
import sys

import torch
import torch.nn as nn

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


# ---- Special-token conventions ----
# Index 0 is <blank> from the CRNN vocab (unused by VG-LC output).
# We add two tokens at the end of the vocab for autoregressive generation.
def vg_lc_vocab_size(crnn_vocab_size: int) -> int:
    """VG-LC output = CRNN vocab + BOS + EOS."""
    return crnn_vocab_size + 2


def bos_eos_indices(crnn_vocab_size: int):
    return crnn_vocab_size, crnn_vocab_size + 1   # BOS, EOS


# ---------- Lattice encoder ----------

class LatticeEncoder(nn.Module):
    """Project 178-dim lattice rows to d_model + positional embedding.

    Input:  (B, T_lat, V_crnn)  — softmax outputs from the CRNN
    Output: (B, T_lat, d_model)
    """

    def __init__(self, crnn_vocab_size: int, d_model: int = 512, max_len: int = 512):
        super().__init__()
        self.proj = nn.Linear(crnn_vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, lattice: torch.Tensor) -> torch.Tensor:
        x = self.proj(lattice)                       # (B, T, d_model)
        T = x.size(1)
        x = x + self.pos_embed[:, :T, :]
        return x


# ---------- Vision encoder ----------

class VisionEncoder(nn.Module):
    """Patchify 32×W image, project to d_model + positional embedding.

    With patch_size=8 and image shape (32, 200) → 4 × 25 = 100 patches.
    For variable W, number of patches = (32/8) × (W/8) = 4 × (W/8).

    Input:  (B, 1, H, W)
    Output: (B, N_patches, d_model)
    """

    def __init__(self, d_model: int = 512, patch_size: int = 8, img_h: int = 32,
                 max_patches: int = 512):
        super().__init__()
        self.patch_size = patch_size
        self.img_h = img_h
        self.n_rows = img_h // patch_size            # 4 for 32-tall image + patch 8
        self.proj = nn.Linear(patch_size * patch_size, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B, _, H, W = images.shape
        assert H == self.img_h, f"Expected H={self.img_h}, got {H}"
        p = self.patch_size

        # Unfold into non-overlapping 8x8 patches
        # (B, 1, H, W) -> (B, 1, H/p, p, W/p, p)
        x = images.unfold(2, p, p).unfold(3, p, p)
        # x: (B, 1, n_rows, n_cols, p, p)
        B_, C_, nr, nc, ph, pw = x.shape
        # Reorder to (B, N_patches, p*p) where N = nr * nc
        x = x.permute(0, 2, 3, 1, 4, 5).reshape(B, nr * nc, ph * pw * C_)
        x = self.proj(x)                             # (B, N, d_model)
        N = x.size(1)
        x = x + self.pos_embed[:, :N, :]
        return x


# ---------- VG-LC decoder block ----------

class VGLCBlock(nn.Module):
    """One decoder block: self-attn + cross-attn(lattice) + cross-attn(image) + FFN.

    This is the key architectural novelty — two cross-attention stages per block,
    one for each information source.
    """

    def __init__(self, d_model: int = 512, n_heads: int = 8,
                 d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads,
                                                dropout=dropout, batch_first=True)
        self.cross_attn_lat = nn.MultiheadAttention(d_model, n_heads,
                                                     dropout=dropout, batch_first=True)
        self.cross_attn_img = nn.MultiheadAttention(d_model, n_heads,
                                                     dropout=dropout, batch_first=True)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        # Pre-LN style
        self.ln_self = nn.LayerNorm(d_model)
        self.ln_cross_lat = nn.LayerNorm(d_model)
        self.ln_cross_img = nn.LayerNorm(d_model)
        self.ln_ff = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, lat_mem, img_mem, tgt_mask=None,
                lat_key_padding_mask=None, img_key_padding_mask=None):
        # Self-attention
        h = self.ln_self(x)
        attn_out, _ = self.self_attn(h, h, h, attn_mask=tgt_mask, need_weights=False)
        x = x + self.dropout(attn_out)

        # Cross-attention to lattice
        h = self.ln_cross_lat(x)
        attn_out, _ = self.cross_attn_lat(
            h, lat_mem, lat_mem,
            key_padding_mask=lat_key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout(attn_out)

        # Cross-attention to image patches
        h = self.ln_cross_img(x)
        attn_out, _ = self.cross_attn_img(
            h, img_mem, img_mem,
            key_padding_mask=img_key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout(attn_out)

        # Feed-forward
        h = self.ln_ff(x)
        x = x + self.ff(h)

        return x


# ---------- Full VG-LC model ----------

class VGLC(nn.Module):
    """VG-LC: Vision-Grounded Lattice Correction.

    Composition:
      - LatticeEncoder: 178-dim lattice rows → 512-dim per position
      - VisionEncoder:  8×8 patches of 32×W image → 512-dim per patch
      - 6 × VGLCBlock:  autoregressive decoder with dual cross-attention
      - Output projection → vocab logits
    """

    def __init__(self,
                 crnn_vocab_size: int = 178,      # size of CRNN's lattice width
                 d_model: int = 512,
                 n_heads: int = 8,
                 n_layers: int = 6,
                 d_ff: int = 2048,
                 dropout: float = 0.1,
                 max_tgt_len: int = 256,
                 max_lat_len: int = 512,
                 max_img_patches: int = 512):
        super().__init__()

        self.crnn_vocab_size = crnn_vocab_size
        self.vocab_size = vg_lc_vocab_size(crnn_vocab_size)   # +2 for BOS/EOS
        self.d_model = d_model

        # Lattice and vision encoders
        self.lattice_encoder = LatticeEncoder(
            crnn_vocab_size=crnn_vocab_size,
            d_model=d_model,
            max_len=max_lat_len,
        )
        self.vision_encoder = VisionEncoder(
            d_model=d_model,
            max_patches=max_img_patches,
        )

        # Decoder input embeddings
        self.token_embed = nn.Embedding(self.vocab_size, d_model)
        self.tgt_pos_embed = nn.Parameter(torch.zeros(1, max_tgt_len, d_model))
        nn.init.trunc_normal_(self.tgt_pos_embed, std=0.02)

        # Decoder stack
        self.blocks = nn.ModuleList([
            VGLCBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.ln_final = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, self.vocab_size)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight, std=0.02)

    @staticmethod
    def causal_mask(size: int, device):
        """Standard causal (lower-triangular) attention mask for autoregressive decoding."""
        return torch.triu(torch.ones(size, size, device=device, dtype=torch.bool),
                          diagonal=1)

    def forward(self,
                images: torch.Tensor,            # (B, 1, 32, W)
                lattices: torch.Tensor,           # (B, T_lat, V_crnn)
                tgt_tokens: torch.Tensor,         # (B, L)
                lat_key_padding_mask=None,        # (B, T_lat) True where PAD
                img_key_padding_mask=None,        # (B, N_patches) True where PAD
                ) -> torch.Tensor:
        # Encode lattice + image
        lat_mem = self.lattice_encoder(lattices)         # (B, T_lat, d_model)
        img_mem = self.vision_encoder(images)             # (B, N_patches, d_model)

        # Embed target tokens + positional
        B, L = tgt_tokens.shape
        x = self.token_embed(tgt_tokens) + self.tgt_pos_embed[:, :L, :]

        # Causal mask for self-attention
        tgt_mask = self.causal_mask(L, tgt_tokens.device)

        # Stack of decoder blocks
        for block in self.blocks:
            x = block(x, lat_mem, img_mem, tgt_mask,
                      lat_key_padding_mask=lat_key_padding_mask,
                      img_key_padding_mask=img_key_padding_mask)

        x = self.ln_final(x)
        logits = self.output_proj(x)                      # (B, L, vocab_size)
        return logits

    @torch.no_grad()
    def generate(self, images, lattices, bos_idx: int, eos_idx: int,
                 max_len: int = 128,
                 lat_key_padding_mask=None,
                 img_key_padding_mask=None,
                 beam_width: int = 1,
                 length_penalty: float = 0.7,
                 repetition_penalty: float = 1.2) -> torch.Tensor:
        """Autoregressive decoding — greedy if beam_width=1, otherwise beam search.

        Beam search + length penalty + repetition penalty together combat the
        hallucination failure mode where the decoder ignores its input and
        generates fluent-but-wrong text based on language-model prior.

        Args:
            beam_width: 1 = greedy (fast); 3–5 = beam (better quality, slower)
            length_penalty: >0 discourages overlong outputs (0.7 is standard)
            repetition_penalty: >1 discourages repeating same tokens

        Returns:
            (B, L_gen) integer tokens, padded with EOS for finished sequences
        """
        if beam_width <= 1:
            return self._generate_greedy(images, lattices, bos_idx, eos_idx,
                                          max_len, lat_key_padding_mask,
                                          img_key_padding_mask, repetition_penalty)
        return self._generate_beam(images, lattices, bos_idx, eos_idx,
                                    max_len, beam_width, length_penalty,
                                    repetition_penalty,
                                    lat_key_padding_mask, img_key_padding_mask)

    @torch.no_grad()
    def _generate_greedy(self, images, lattices, bos_idx, eos_idx, max_len,
                          lat_key_padding_mask, img_key_padding_mask,
                          repetition_penalty: float = 1.0) -> torch.Tensor:
        """Greedy decoding with optional repetition penalty."""
        self.eval()
        device = images.device
        B = images.size(0)
        lat_mem = self.lattice_encoder(lattices)
        img_mem = self.vision_encoder(images)

        tokens = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
        done = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len):
            L = tokens.size(1)
            x = self.token_embed(tokens) + self.tgt_pos_embed[:, :L, :]
            tgt_mask = self.causal_mask(L, device)
            for block in self.blocks:
                x = block(x, lat_mem, img_mem, tgt_mask,
                          lat_key_padding_mask=lat_key_padding_mask,
                          img_key_padding_mask=img_key_padding_mask)
            x = self.ln_final(x)
            logits = self.output_proj(x[:, -1, :])         # (B, vocab_size)

            # Apply repetition penalty: discount already-emitted tokens
            if repetition_penalty != 1.0:
                for b in range(B):
                    for prev_tok in tokens[b].tolist():
                        if prev_tok == bos_idx:
                            continue
                        if logits[b, prev_tok] > 0:
                            logits[b, prev_tok] /= repetition_penalty
                        else:
                            logits[b, prev_tok] *= repetition_penalty

            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(done, torch.full_like(next_tok, eos_idx), next_tok)
            tokens = torch.cat([tokens, next_tok.unsqueeze(1)], dim=1)
            done = done | (next_tok == eos_idx)
            if done.all():
                break

        return tokens

    @torch.no_grad()
    def _generate_beam(self, images, lattices, bos_idx, eos_idx,
                        max_len: int, beam_width: int,
                        length_penalty: float,
                        repetition_penalty: float,
                        lat_key_padding_mask, img_key_padding_mask) -> torch.Tensor:
        """Beam search with length penalty. Processes batch items independently.

        Returns (B, L_gen_max) padded with EOS. L_gen_max varies per batch.
        """
        self.eval()
        device = images.device
        B = images.size(0)

        # Encode once per example
        lat_mem_all = self.lattice_encoder(lattices)        # (B, T, d)
        img_mem_all = self.vision_encoder(images)           # (B, N, d)

        results = []
        max_result_len = 0

        for b in range(B):
            # Replicate memory for beam_width copies of this one example
            lat_mem = lat_mem_all[b:b+1].expand(beam_width, -1, -1).contiguous()
            img_mem = img_mem_all[b:b+1].expand(beam_width, -1, -1).contiguous()

            # Initialize beams: all start with BOS, all with log_prob 0
            beams = torch.full((beam_width, 1), bos_idx, dtype=torch.long, device=device)
            scores = torch.zeros(beam_width, device=device)
            # Only the first beam is "active" initially (others are duplicates); we'll handle this
            scores[1:] = -1e9     # force exploration from a single starting beam first step

            done_beams = []       # list of (score, sequence) for finished beams

            for step in range(max_len):
                L = beams.size(1)
                x = self.token_embed(beams) + self.tgt_pos_embed[:, :L, :]
                tgt_mask = self.causal_mask(L, device)
                for block in self.blocks:
                    x = block(x, lat_mem, img_mem, tgt_mask,
                              lat_key_padding_mask=lat_key_padding_mask,
                              img_key_padding_mask=img_key_padding_mask)
                x = self.ln_final(x)
                logits = self.output_proj(x[:, -1, :])       # (beam_width, V)

                # Repetition penalty
                if repetition_penalty != 1.0:
                    for b_i in range(beam_width):
                        for prev_tok in beams[b_i].tolist():
                            if prev_tok == bos_idx:
                                continue
                            if logits[b_i, prev_tok] > 0:
                                logits[b_i, prev_tok] /= repetition_penalty
                            else:
                                logits[b_i, prev_tok] *= repetition_penalty

                log_probs = torch.log_softmax(logits, dim=-1)   # (beam_width, V)
                V = log_probs.size(-1)

                # Expand: new total score for every (beam, vocab) combination
                total_scores = scores.unsqueeze(1) + log_probs   # (beam_width, V)
                flat = total_scores.view(-1)                     # (beam_width * V,)

                # Pick top-k across all combinations
                top_scores, top_indices = flat.topk(beam_width)
                parent_beams = top_indices // V
                next_toks = top_indices % V

                # Build new beams
                new_beams = torch.cat([beams[parent_beams], next_toks.unsqueeze(1)], dim=1)

                # Separate finished beams (ending with EOS) from active ones
                still_active = []
                still_active_scores = []
                for i in range(beam_width):
                    if next_toks[i].item() == eos_idx:
                        # length penalty: longer sequences get less penalty
                        seq_len = new_beams.size(1)
                        lp = ((5 + seq_len) / 6) ** length_penalty
                        done_beams.append((top_scores[i].item() / lp,
                                            new_beams[i].tolist()))
                    else:
                        still_active.append(new_beams[i])
                        still_active_scores.append(top_scores[i])

                if not still_active:
                    break

                beams = torch.stack(still_active)
                scores = torch.tensor(still_active_scores, device=device)

                # Pad beams back to beam_width if some finished
                if beams.size(0) < beam_width:
                    pad_count = beam_width - beams.size(0)
                    beams = torch.cat([beams, beams[-1:].expand(pad_count, -1).clone()], dim=0)
                    scores = torch.cat([scores,
                                         torch.full((pad_count,), -1e9, device=device)])

            # If no beam finished, take the best active one
            if not done_beams:
                best_idx = scores.argmax()
                done_beams.append((scores[best_idx].item(), beams[best_idx].tolist()))

            # Return the best finished beam
            done_beams.sort(key=lambda x: -x[0])
            best_seq = done_beams[0][1]
            results.append(best_seq)
            max_result_len = max(max_result_len, len(best_seq))

        # Pad all result sequences to the max length with EOS
        padded = torch.full((B, max_result_len), eos_idx, dtype=torch.long, device=device)
        for i, seq in enumerate(results):
            padded[i, :len(seq)] = torch.tensor(seq, device=device)
        return padded


# --------------------------- CLI sanity check ---------------------------

if __name__ == "__main__":
    print("VG-LC architecture smoke test...")
    model = VGLC(crnn_vocab_size=178)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"VG-LC params: {n_params/1e6:.2f}M (expected ~30M)")

    B = 2
    W = 200
    T_lat = W // 4   # = 50 for width 200
    L = 10
    V_crnn = 178

    images = torch.randn(B, 1, 32, W)
    # Random lattice (we'd normally get this from the CRNN, softmax normalized)
    lattices = torch.softmax(torch.randn(B, T_lat, V_crnn), dim=-1)
    bos = model.crnn_vocab_size
    eos = model.crnn_vocab_size + 1
    tgt = torch.randint(1, V_crnn, (B, L))
    tgt[:, 0] = bos

    print(f"Images:   {tuple(images.shape)}")
    print(f"Lattices: {tuple(lattices.shape)}")
    print(f"Tokens:   {tuple(tgt.shape)}")

    logits = model(images, lattices, tgt)
    print(f"Output:   {tuple(logits.shape)}  (expected (B={B}, L={L}, V={model.vocab_size}))")

    # Sanity check generate
    print("\nTesting greedy generate (max_len=20)...")
    generated = model.generate(images, lattices, bos_idx=bos, eos_idx=eos, max_len=20)
    print(f"Generated: {tuple(generated.shape)}")

    print("\nOK.")
