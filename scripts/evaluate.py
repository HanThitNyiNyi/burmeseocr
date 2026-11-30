"""
Evaluation utilities for the yayshay CRNN.

Provides:
  - levenshtein(a, b): edit distance between two strings (characters)
  - cer(preds, truths): mean Character Error Rate over a batch
  - evaluate_model(model, dataset, vocab): run model on a Dataset and return
    CER + example predictions

Used both during training (periodic val CER) and standalone
(`python evaluate.py --checkpoint path/to/ckpt.pt --split appen_test`).
"""

import argparse
import io
import sys
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from config import CHECKPOINT_DIR
from ocr_data import (
    AlexbeatsonDataset, AppenLineDataset, Vocab, ctc_collate,
)
from model import CRNN


# --------------------------- CER ---------------------------

def levenshtein(a: str, b: str) -> int:
    """Classic character-level Levenshtein edit distance."""
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    prev_row = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr_row = [i]
        for j, cb in enumerate(b, start=1):
            insertions = prev_row[j] + 1
            deletions = curr_row[j - 1] + 1
            substitutions = prev_row[j - 1] + (ca != cb)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]


def cer(preds: List[str], truths: List[str]) -> float:
    """Mean CER = sum(edits) / sum(truth_lengths). Returns a fraction in [0, ∞)."""
    total_edits = 0
    total_chars = 0
    for pred, truth in zip(preds, truths):
        total_edits += levenshtein(pred, truth)
        total_chars += len(truth)
    if total_chars == 0:
        return 0.0
    return total_edits / total_chars


# --------------------------- evaluation loop ---------------------------

def evaluate_model(
    model: torch.nn.Module,
    dataset,
    vocab: Vocab,
    device: str = "cpu",
    batch_size: int = 8,
    max_samples: int = None,
    verbose: bool = False,
    lm=None,
    lm_alpha: float = 0.3,
    beam_width: int = 20,
    post_ocr=None,
    post_ocr_bos: int = None,
    post_ocr_eos: int = None,
    post_ocr_pad: int = 0,
    post_ocr_vocab=None,
) -> Tuple[float, List[Tuple[str, str]]]:
    """Run model on dataset and return (CER, example_pairs).

    Decoding modes:
        lm is None         → greedy CTC
        lm is given        → CTC prefix beam search + n-gram LM shallow fusion
    Optional post-OCR:
        post_ocr is given  → apply Transformer-S2S correction on top of decode

    Beam search is pure Python → 10-50x slower than greedy. On 113 Appen test
    samples expect ~1-2 min. Beam=20, alpha=0.3 are reasonable defaults.

    example_pairs = [(ground_truth, prediction), ...] — up to 10 for inspection.
    """
    def collate_fn(batch):
        return ctc_collate(batch, vocab)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_fn, num_workers=0)

    model.eval()
    model.to(device)
    if post_ocr is not None:
        post_ocr.eval()
        post_ocr.to(device)
        from post_ocr_model import decode_tokens as _s2s_decode_char
        from syllable_tokenizer import SyllableVocab as _SyllableVocab
        _s2s_vocab = post_ocr_vocab if post_ocr_vocab is not None else vocab
        _s2s_is_syllable = isinstance(_s2s_vocab, _SyllableVocab)
    all_preds = []
    all_truths = []

    # Lazy import so greedy path doesn't require ctc_lm_decode
    if lm is not None:
        from ctc_lm_decode import ctc_beam_search_with_lm

    with torch.no_grad():
        for batch_idx, (images, _targets, _tgt_lens, _inp_lens, raw_labels) in enumerate(loader):
            if max_samples is not None and len(all_truths) >= max_samples:
                break
            images = images.to(device)
            log_probs = model(images)                       # (T, B, V)
            B = log_probs.size(1)

            # Stage 1: decode (greedy or LM-fusion beam search)
            decoded_batch = []
            for i in range(B):
                if lm is not None:
                    decoded = ctc_beam_search_with_lm(
                        log_probs[:, i, :], vocab, lm=lm,
                        beam_width=beam_width, alpha=lm_alpha,
                        blank_idx=vocab.blank_idx,
                    )
                else:
                    preds_i = log_probs[:, i, :].argmax(dim=-1)
                    decoded = vocab.decode(preds_i.tolist())
                decoded_batch.append(decoded)

            # Stage 2: optional Post-OCR S2S correction
            if post_ocr is not None:
                # Tokenize each decoded string via the S2S vocab (char or syllable)
                encoded = [_s2s_vocab.encode(d)[:200] for d in decoded_batch]
                max_src = max(1, max(len(e) for e in encoded))
                src_tensor = torch.full((len(encoded), max_src),
                                         post_ocr_pad, dtype=torch.long)
                for i, ids in enumerate(encoded):
                    src_tensor[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                src_tensor = src_tensor.to(device)
                gen = post_ocr.generate(src_tensor,
                                         bos_idx=post_ocr_bos,
                                         eos_idx=post_ocr_eos,
                                         max_len=200)
                if _s2s_is_syllable:
                    decoded_batch = [
                        _s2s_vocab.decode(gen[i].tolist())
                        for i in range(gen.size(0))
                    ]
                else:
                    decoded_batch = [
                        _s2s_decode_char(gen[i].tolist(), _s2s_vocab,
                                         post_ocr_bos, post_ocr_eos, post_ocr_pad)
                        for i in range(gen.size(0))
                    ]

            # Collect
            for i in range(B):
                all_preds.append(decoded_batch[i])
                all_truths.append(raw_labels[i])
                if verbose and batch_idx < 2 and i < 3:
                    print(f"    truth: {raw_labels[i][:60]!r}")
                    print(f"    pred : {decoded_batch[i][:60]!r}")

    score = cer(all_preds, all_truths)
    examples = list(zip(all_truths[:10], all_preds[:10]))
    return score, examples


# --------------------------- CLI ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to a .pt checkpoint. If omitted, evaluates random init (CER ≈ 1.0).")
    parser.add_argument("--split", type=str, default="appen_test",
                        choices=["appen_train", "appen_test", "alexbeatson_sample"],
                        help="Which dataset to evaluate on.")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Optional cap on samples (for a fast eval).")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--lm-path", type=str, default=None,
                        help="Path to char n-gram LM JSON (from build_char_lm.py). "
                             "If given, uses CTC+LM beam search instead of greedy.")
    parser.add_argument("--lm-alpha", type=float, default=0.3,
                        help="LM mixing coefficient (shallow fusion weight)")
    parser.add_argument("--beam-width", type=int, default=20,
                        help="CTC beam search width (only used if --lm-path given)")
    parser.add_argument("--post-ocr-checkpoint", type=str, default=None,
                        help="Path to Post-OCR Transformer-S2S checkpoint. "
                             "If given, applies correction on top of (greedy or LM) decode.")
    parser.add_argument("--post-ocr-syllable-vocab", type=str, default=None,
                        help="Path to syllable_vocab.json. If given, the Post-OCR "
                             "corrector is treated as syllable-tokenized (matches "
                             "the myOCR paper). Otherwise char-level is assumed.")
    args = parser.parse_args()

    lm = None
    if args.lm_path:
        from ctc_lm_decode import CharNGramLM
        print(f"Loading LM: {args.lm_path}  alpha={args.lm_alpha}  beam={args.beam_width}")
        lm = CharNGramLM.load(args.lm_path)
        print(f"  LM: {args.lm_path}  n={lm.n}  contexts={len(lm.contexts)}")

    post_ocr = None
    post_ocr_bos = post_ocr_eos = None
    post_ocr_pad = 0
    post_ocr_vocab = None
    if args.post_ocr_checkpoint:
        from post_ocr_model import PostOCRS2S, bos_eos_pad_indices
        if args.post_ocr_syllable_vocab:
            from syllable_tokenizer import SyllableVocab
            post_ocr_vocab = SyllableVocab.load(args.post_ocr_syllable_vocab)
            post_ocr_bos = post_ocr_vocab.bos_idx
            post_ocr_eos = post_ocr_vocab.eos_idx
            post_ocr_pad = post_ocr_vocab.PAD_IDX
            s2s_vocab_size = post_ocr_vocab.size
            print(f"Loading Post-OCR (syllable) from: {args.post_ocr_checkpoint}")
            print(f"  Syllable vocab: size={post_ocr_vocab.size}  "
                  f"BOS={post_ocr_bos}  EOS={post_ocr_eos}  PAD={post_ocr_pad}  UNK={post_ocr_vocab.unk_idx}")
        else:
            _v = Vocab()
            post_ocr_vocab = _v
            post_ocr_bos, post_ocr_eos, post_ocr_pad = bos_eos_pad_indices(_v.size)
            s2s_vocab_size = _v.size + 2
            print(f"Loading Post-OCR (char) from: {args.post_ocr_checkpoint}")
        post_ocr = PostOCRS2S(vocab_size=s2s_vocab_size, pad_idx=post_ocr_pad)
        s2s_ckpt = torch.load(args.post_ocr_checkpoint, map_location=args.device)
        state = s2s_ckpt["model_state"] if "model_state" in s2s_ckpt else s2s_ckpt
        post_ocr.load_state_dict(state)
        n_params = sum(p.numel() for p in post_ocr.parameters())
        print(f"  Post-OCR S2S: {n_params/1e6:.2f}M params")

    vocab = Vocab()

    # Auto-detect STN usage from the checkpoint (saved by train.py)
    use_stn = False
    ckpt = None
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=args.device)
        if isinstance(ckpt, dict) and "use_stn" in ckpt:
            use_stn = bool(ckpt["use_stn"])
        elif isinstance(ckpt, dict) and "model_state" in ckpt:
            # Legacy checkpoint — infer by looking for stn.* keys in state
            use_stn = any(k.startswith("stn.") for k in ckpt["model_state"].keys())
        print(f"Checkpoint has use_stn={use_stn}")

    model = CRNN(vocab_size=vocab.size, use_stn=use_stn)

    if ckpt is not None:
        print(f"Loading checkpoint: {args.checkpoint}")
        state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(state)
    else:
        print("No checkpoint given — evaluating RANDOM init (expect CER ≈ 1.0)")

    print(f"Loading dataset split: {args.split}")
    if args.split == "appen_train":
        ds = AppenLineDataset(split="train")
    elif args.split == "appen_test":
        ds = AppenLineDataset(split="test")
    elif args.split == "alexbeatson_sample":
        ds = AlexbeatsonDataset(limit=args.max_samples or 200)

    print(f"Dataset size: {len(ds)}")
    print("Running evaluation...")
    score, examples = evaluate_model(model, ds, vocab, device=args.device,
                                     max_samples=args.max_samples, verbose=True,
                                     lm=lm, lm_alpha=args.lm_alpha,
                                     beam_width=args.beam_width,
                                     post_ocr=post_ocr,
                                     post_ocr_bos=post_ocr_bos,
                                     post_ocr_eos=post_ocr_eos,
                                     post_ocr_pad=post_ocr_pad,
                                     post_ocr_vocab=post_ocr_vocab)
    print()
    print(f"CER: {score:.4f}  ({score*100:.2f}%)")
    print()
    print("Example predictions (first 10):")
    for i, (truth, pred) in enumerate(examples):
        edits = levenshtein(pred, truth)
        print(f"  [{i}] edits={edits:2d}  truth_len={len(truth):3d}")
        print(f"       truth: {truth[:80]!r}")
        print(f"       pred : {pred[:80]!r}")


if __name__ == "__main__":
    main()
