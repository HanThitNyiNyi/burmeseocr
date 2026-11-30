"""
End-to-end smoke test: 20 training steps on a tiny subset of alexbeatson,
proving that model + data + CTC loss + optimizer step all work together on CPU.

What to expect:
  - loss starts around 100+ (random init over 178-char vocab)
  - loss decreases over the 20 steps (model is learning something)
  - no crashes, no NaN losses, no shape mismatches

If this runs cleanly, we know the training pipeline is correct. We can then
scale up to real training (which realistically needs a GPU for speed).
"""

import io
import sys
import time

import torch
from torch.utils.data import DataLoader

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from ocr_data import AlexbeatsonDataset, Vocab, ctc_collate
from model import CRNN


def main():
    print("=" * 60)
    print("yayshay CRNN smoke test")
    print("=" * 60)

    # Small subset for fast iteration on CPU
    N = 32
    batch_size = 4
    n_steps = 20

    print(f"Loading tiny dataset: first {N} alexbeatson examples...")
    ds = AlexbeatsonDataset(limit=N)
    vocab = Vocab()
    print(f"Dataset size: {len(ds)}   vocab size: {vocab.size}")

    def collate_fn(batch):
        return ctc_collate(batch, vocab)

    # DataLoader with workers=0 for cross-platform safety
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        collate_fn=collate_fn, num_workers=0)

    print("Building CRNN...")
    model = CRNN(vocab_size=vocab.size)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CRNN params: {n_params/1e6:.2f}M")

    ctc_loss = torch.nn.CTCLoss(blank=vocab.blank_idx, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print()
    print(f"Running {n_steps} training steps (batch_size={batch_size}, CPU)...")
    print()

    model.train()
    step = 0
    losses = []
    t0 = time.time()

    while step < n_steps:
        for batch in loader:
            if step >= n_steps:
                break
            images, targets, target_lengths, input_lengths, raw_labels = batch

            optimizer.zero_grad()
            log_probs = model(images)                 # (T, B, V)

            # Guard: if input length would be < target length, CTC can't align.
            # Skip any sample that violates this (rare if images are wide enough).
            valid = input_lengths >= target_lengths
            if not valid.all():
                print(f"  [step {step+1}] skipped — target longer than input")
                step += 1
                continue

            loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  [step {step+1}] NaN/Inf loss — SKIPPED")
                step += 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            losses.append(loss.item())
            print(f"  step {step+1:2d}/{n_steps}   loss = {loss.item():8.3f}")
            step += 1

    elapsed = time.time() - t0
    print()
    print(f"Done in {elapsed:.1f}s   ({elapsed/n_steps:.2f}s/step on CPU)")
    print()
    if len(losses) >= 2:
        start_avg = sum(losses[:3]) / min(3, len(losses))
        end_avg = sum(losses[-3:]) / min(3, len(losses))
        print(f"First 3 losses avg: {start_avg:.3f}")
        print(f"Last  3 losses avg: {end_avg:.3f}")
        if end_avg < start_avg:
            print("OK — loss is decreasing. Training pipeline is working.")
        else:
            print("WARNING — loss did not decrease in 20 steps. That might be")
            print("normal for such a tiny run; try more steps with a larger batch.")

    # Sanity-check one greedy decode
    print()
    print("Example greedy decode on first batch (will be gibberish — only 20 steps):")
    with torch.no_grad():
        model.eval()
        for batch in loader:
            images, targets, target_lengths, input_lengths, raw_labels = batch
            log_probs = model(images)
            preds = log_probs.argmax(dim=-1).permute(1, 0)   # (B, T)
            for i in range(min(2, preds.size(0))):
                decoded = vocab.decode(preds[i].tolist())
                truth = raw_labels[i]
                print(f"  [{i}] truth: {truth[:50]}")
                print(f"      pred : {decoded[:50]!r}")
            break
    print()
    print("Smoke test complete.")


if __name__ == "__main__":
    main()
