"""
Standalone evaluation for VG-LC on a dataset split, with example predictions.

Mirrors evaluate.py (for CRNN) but runs the two-model pipeline:
    image → frozen CRNN → lattice
    image + lattice → VG-LC → autoregressive decode → text

Usage:
    python evaluate_vg_lc.py \
        --crnn-checkpoint ../models/checkpoints_printed_only_v2/crnn_best.pt \
        --vg-lc-checkpoint ../models/vg_lc_checkpoints/vg_lc_best.pt \
        --split appen_test --max-samples 20 --device cuda
"""

import argparse
import io
import sys

import torch
from torch.utils.data import DataLoader

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from ocr_data import AlexbeatsonDataset, AppenLineDataset, Vocab
from model import CRNN
from vg_lc_model import VGLC, bos_eos_indices
from vg_lc_data import vg_lc_collate, compute_crnn_lattices
from train_vg_lc import levenshtein, cer, decode_generated_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crnn-checkpoint", required=True)
    parser.add_argument("--vg-lc-checkpoint", required=True)
    parser.add_argument("--split", choices=["appen_test", "appen_train", "alexbeatson_sample"],
                        default="appen_test")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    # Beam search parameters — default to beam=5 since greedy is known to
    # hallucinate badly on this architecture.
    parser.add_argument("--beam-width", type=int, default=5,
                        help="Beam search width. 1=greedy; 3-5 recommended for VG-LC.")
    parser.add_argument("--length-penalty", type=float, default=0.7,
                        help=">0 discourages overlong hallucinations")
    parser.add_argument("--repetition-penalty", type=float, default=1.3,
                        help=">1 discourages repeating tokens")
    parser.add_argument("--max-gen-len", type=int, default=160)
    args = parser.parse_args()

    vocab = Vocab()
    bos_idx, eos_idx = bos_eos_indices(vocab.size)

    # Load CRNN
    print(f"Loading CRNN from {args.crnn_checkpoint}")
    crnn = CRNN(vocab_size=vocab.size).to(args.device)
    ckpt = torch.load(args.crnn_checkpoint, map_location=args.device)
    crnn.load_state_dict(ckpt.get("model_state", ckpt))
    crnn.eval()

    # Load VG-LC
    print(f"Loading VG-LC from {args.vg_lc_checkpoint}")
    vg_lc = VGLC(crnn_vocab_size=vocab.size).to(args.device)
    ckpt = torch.load(args.vg_lc_checkpoint, map_location=args.device)
    vg_lc.load_state_dict(ckpt.get("model_state", ckpt))
    vg_lc.eval()

    # Load dataset
    if args.split == "appen_test":
        ds = AppenLineDataset(split="test")
    elif args.split == "appen_train":
        ds = AppenLineDataset(split="train")
    elif args.split == "alexbeatson_sample":
        ds = AlexbeatsonDataset(limit=args.max_samples or 200)

    def collate(batch):
        return vg_lc_collate(batch, vocab, bos_idx, eos_idx)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate, num_workers=0)

    all_preds, all_truths = [], []
    with torch.no_grad():
        for images, _dec_in, _dec_tgt, raw_labels in loader:
            if args.max_samples and len(all_truths) >= args.max_samples:
                break
            images = images.to(args.device)
            lattices = compute_crnn_lattices(crnn, images, device=args.device)
            gen = vg_lc.generate(images, lattices,
                                  bos_idx=bos_idx, eos_idx=eos_idx,
                                  max_len=args.max_gen_len,
                                  beam_width=args.beam_width,
                                  length_penalty=args.length_penalty,
                                  repetition_penalty=args.repetition_penalty)
            for i in range(gen.size(0)):
                pred = decode_generated_tokens(gen[i].tolist(), vocab, bos_idx, eos_idx)
                all_preds.append(pred)
                all_truths.append(raw_labels[i])

    score = cer(all_preds, all_truths)
    print(f"\nCER: {score:.4f}  ({score*100:.2f}%)  on {len(all_truths)} samples")
    print()
    print("Example predictions (first 10):")
    for i in range(min(10, len(all_preds))):
        truth = all_truths[i]
        pred = all_preds[i]
        print(f"  [{i}] edits={levenshtein(pred, truth):2d}  truth_len={len(truth):3d}")
        print(f"       truth: {truth[:80]!r}")
        print(f"       pred : {pred[:80]!r}")


if __name__ == "__main__":
    main()
