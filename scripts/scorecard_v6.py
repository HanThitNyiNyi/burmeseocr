"""
v6 scorecard: evaluate on all 6 datasets + save sample PNGs.

Reports greedy and LM-fused CER per dataset, and saves one
visualization PNG per dataset showing N samples with:
    image | truth | greedy pred | LM pred
"""
import argparse
import io
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from ocr_data import (
    AlexbeatsonDataset, AppenLineDataset, BHSDDataset,
    SyntheticReceiptsDataset, NRCDataset, MyOCRDataset, Vocab,
)
from model import CRNN
from ctc_lm_decode import CharNGramLM, ctc_beam_search_with_lm

try:
    import matplotlib.font_manager as fm
    for p in [Path("fonts"), Path("scripts/fonts"), Path(".")]:
        for f in p.glob("*Myanmar*.ttf"):
            fm.fontManager.addfont(str(f))
    plt.rcParams["font.family"] = ["Noto Sans Myanmar", "Padauk", "DejaVu Sans"]
except Exception:
    pass


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def dataset_cer(preds, truths):
    total_edits = sum(levenshtein(p, t) for p, t in zip(preds, truths))
    total_chars = sum(len(t) for t in truths)
    return total_edits / max(total_chars, 1)


def ctc_greedy(logp: np.ndarray, vocab: Vocab) -> str:
    ids = logp.argmax(axis=-1)
    out = []
    prev = -1
    blank = 0
    for i in ids:
        if i != prev and i != blank:
            out.append(int(i))
        prev = int(i)
    return "".join(vocab.idx_to_char[i] for i in out if i < len(vocab.idx_to_char))


def predict_one(model, vocab, img_np, device, lm=None, alpha=0.2, beam=20):
    import cv2
    if img_np.ndim == 3:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    h, w = img_np.shape[:2]
    if h != 32:
        new_w = max(16, int(round(w * 32 / h)))
        img = cv2.resize(img_np, (new_w, 32), interpolation=cv2.INTER_LINEAR)
    else:
        img = img_np
    x = torch.from_numpy(img.astype(np.float32)).unsqueeze(0).unsqueeze(0) / 255.0
    x = x.to(device)
    with torch.no_grad():
        logits = model(x)
        if logits.dim() == 3 and logits.shape[0] != 1:
            logits = logits.transpose(0, 1)
        logp = torch.log_softmax(logits, dim=-1).cpu().numpy()[0]
    greedy = ctc_greedy(logp, vocab)
    if lm is not None:
        try:
            lm_pred = ctc_beam_search_with_lm(logp, vocab, lm,
                                              alpha=alpha, beam_width=beam)
        except Exception as e:
            lm_pred = greedy
    else:
        lm_pred = greedy
    return greedy, lm_pred


def eval_dataset(model, vocab, device, ds, name, lm=None, alpha=0.2, beam=20,
                 max_samples=None, post_ocr=None):
    print(f"\n=== {name} ===")
    print(f"  size: {len(ds)}")
    n = min(len(ds), max_samples) if max_samples else len(ds)
    greedy_preds, lm_preds, post_preds, truths, imgs = [], [], [], [], []
    for i in range(n):
        try:
            item = ds[i]
            img, truth = item[0], item[1]
        except Exception as e:
            print(f"  skip [{i}]: {e}")
            continue
        g, lp = predict_one(model, vocab, img, device, lm, alpha, beam)
        greedy_preds.append(g)
        lm_preds.append(lp)
        # Post-OCR correction applied on top of LM-fused output
        if post_ocr is not None:
            try:
                post_preds.append(post_ocr(lp))
            except Exception as e:
                post_preds.append(lp)
        else:
            post_preds.append(lp)
        truths.append(truth)
        if len(imgs) < 5:
            imgs.append(img)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{n}")
    greedy_cer = dataset_cer(greedy_preds, truths)
    lm_cer = dataset_cer(lm_preds, truths)
    post_cer = dataset_cer(post_preds, truths)
    print(f"  greedy CER: {greedy_cer:.4f} ({greedy_cer*100:.2f}%)")
    if lm:
        print(f"  LM CER:     {lm_cer:.4f} ({lm_cer*100:.2f}%)")
    if post_ocr is not None:
        print(f"  post CER:   {post_cer:.4f} ({post_cer*100:.2f}%)")
    return {"name": name, "n": len(truths),
            "greedy_cer": greedy_cer, "lm_cer": lm_cer, "post_cer": post_cer,
            "truths": truths, "greedy": greedy_preds, "lm": lm_preds,
            "post": post_preds, "imgs": imgs}


def save_samples_png(result, out_path, num=3):
    name = result["name"]
    imgs = result["imgs"]
    if not imgs:
        print(f"  no samples for {name}")
        return
    num = min(num, len(imgs))
    fig, axes = plt.subplots(num, 1, figsize=(14, num * 3))
    if num == 1:
        axes = [axes]
    for i in range(num):
        axes[i].imshow(imgs[i], cmap="gray", aspect="auto")
        axes[i].axis("off")
        axes[i].set_title(
            f"[{i}] truth : {result['truths'][i][:80]}\n"
            f"    greedy: {result['greedy'][i][:80]}\n"
            f"    LM    : {result['lm'][i][:80]}",
            fontsize=9, loc="left", family="monospace"
        )
    fig.suptitle(
        f"{name}  —  greedy CER {result['greedy_cer']*100:.2f}% | "
        f"LM CER {result['lm_cer']*100:.2f}%  (n={result['n']})",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/checkpoints/crnn_best.pt")
    ap.add_argument("--lm-path", default="lm_cache/char_lm_4gram_v5.json")
    ap.add_argument("--syl-lm-path", default=None,
                    help="Syllable n-gram LM for post-OCR correction. "
                         "If set, adds a 3rd 'post' CER column.")
    ap.add_argument("--post-margin", type=float, default=0.5,
                    help="Correction must beat original by this many nats to apply.")
    ap.add_argument("--synthetic-root", default="/workspace/synthetic_v6")
    ap.add_argument("--out-dir", default="scorecard_v6")
    ap.add_argument("--num-samples", type=int, default=3)
    ap.add_argument("--max-eval", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--beam-width", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading vocab + model...")
    vocab = Vocab()
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    state = ckpt.get("model_state", ckpt.get("model", ckpt.get("state_dict", ckpt)))
    use_stn = ckpt.get("use_stn", False) if isinstance(ckpt, dict) else False
    model = CRNN(vocab_size=vocab.size, use_stn=use_stn).to(args.device)
    model.load_state_dict(state)
    model.eval()
    print(f"  model loaded (use_stn={use_stn})")

    print("Loading LM...")
    lm = CharNGramLM.load(args.lm_path)
    print(f"  LM loaded")

    post_ocr = None
    if args.syl_lm_path:
        print(f"Loading post-OCR corrector from {args.syl_lm_path}...")
        from post_ocr_correct import PostOCRCorrector
        post_ocr = PostOCRCorrector.load(args.syl_lm_path, margin=args.post_margin)
        print(f"  post-OCR ready ({len(post_ocr.known_syls)} known syllables)")

    results = {}
    tasks = [
        ("appen_test", "Appen receipts (test)",
         lambda: AppenLineDataset(split="test")),
        ("alexbeatson", "Alexbeatson (printed Burmese)",
         lambda: AlexbeatsonDataset()),
        ("bhsd", "BHSD (handwritten chars)",
         lambda: BHSDDataset()),
        ("nrc", "NRC (handwritten dates)",
         lambda: NRCDataset()),
        ("myocr", "myOCR (printed Burmese)",
         lambda: MyOCRDataset()),
        ("synthetic", "Synthetic v6 (own regen)",
         lambda: SyntheticReceiptsDataset(root=Path(args.synthetic_root))),
    ]

    for key, display_name, loader in tasks:
        try:
            ds = loader()
            r = eval_dataset(model, vocab, args.device, ds, display_name,
                             lm=lm, alpha=args.alpha, beam=args.beam_width,
                             max_samples=args.max_eval, post_ocr=post_ocr)
            save_samples_png(r, out_dir / f"{key}.png", args.num_samples)
            results[key] = {k: v for k, v in r.items()
                            if k not in ["truths", "greedy", "lm", "post", "imgs"]}
        except Exception as e:
            print(f"  {display_name} failed: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()

    with open(out_dir / "cer_table.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("SCORECARD")
    print("=" * 70)
    if post_ocr is not None:
        print(f"{'Dataset':<38} {'n':>5} {'greedy':>9} {'LM':>9} {'post':>9}")
        print("-" * 76)
        for k, v in results.items():
            print(f"{v['name']:<38} {v['n']:>5} "
                  f"{v['greedy_cer']*100:>8.2f}% {v['lm_cer']*100:>8.2f}% "
                  f"{v.get('post_cer',0)*100:>8.2f}%")
    else:
        print(f"{'Dataset':<40} {'n':>6} {'greedy':>10} {'LM':>10}")
        print("-" * 70)
        for k, v in results.items():
            print(f"{v['name']:<40} {v['n']:>6} "
                  f"{v['greedy_cer']*100:>9.2f}% {v['lm_cer']*100:>9.2f}%")
    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
