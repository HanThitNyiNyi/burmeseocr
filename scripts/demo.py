"""
demo.py — one-command inference demo for the yayshay Burmese receipt OCR model.

Downloads the pretrained CRNN + 4-gram LM from HuggingFace Hub on first run
(cached locally thereafter), loads sample images from two domains (Appen
receipts and NRC handwritten dates), and produces a visualization showing
each input image above its greedy and LM-fusion predictions.

Outputs saved to --out-dir (default: demo_output/), one PNG per dataset
with N stacked samples (N controlled by --num-per-dataset, default 3):

    sample_appen_receipts.png       Appen receipt lines (hybrid printed + handwritten)
    sample_bhsd_handwritten.png     BHSD handwritten Burmese sentences
    sample_myocr_printed.png        myOCR printed Burmese (books/press)
    sample_nrc_dates.png            NRC handwritten dates (if --no-nrc not set)

Usage:

    # Default — runs on built-in Appen + NRC samples, saves PNGs
    python demo.py

    # With your own image (text output only, no NRC sample)
    python demo.py --image path/to/receipt_line.png

    # Only the receipt example, no NRC (skips HF data gating)
    python demo.py --no-nrc

    # Using a specific HF model (if you have a fine-tuned variant)
    python demo.py --hf-repo your-username/your-model
"""

import argparse
import io
import sys
import unicodedata
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


DEFAULT_HF_REPO = "ethanhan12/burmese_receipt_ocr_yayshay"


def download_model(repo_id: str, cache_dir: Path) -> tuple:
    """Fetch crnn_best.pt + char_lm_4gram.json from HuggingFace Hub.
    Returns (ckpt_path, lm_path)."""
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading model from HF repo: {repo_id}")
    print(f"  (cached at {cache_dir} after first download)")

    ckpt_path = hf_hub_download(
        repo_id=repo_id, filename="crnn_best.pt",
        local_dir=str(cache_dir),
    )
    # Try both naming conventions — the file may be char_lm_4gram.json or
    # char_lm_4gram_v5.json depending on how you uploaded it.
    lm_path = None
    for lm_name in ("char_lm_4gram.json", "char_lm_4gram_v5.json"):
        try:
            lm_path = hf_hub_download(
                repo_id=repo_id, filename=lm_name,
                local_dir=str(cache_dir),
            )
            break
        except Exception:
            continue
    if lm_path is None:
        raise FileNotFoundError(
            f"Could not find char_lm_4gram.json in repo {repo_id}. "
            f"Check the HF repo's Files tab."
        )

    print(f"  CRNN: {ckpt_path}")
    print(f"  LM:   {lm_path}")
    return ckpt_path, lm_path


def load_model(ckpt_path: str, device: str):
    """Load the CRNN with STN auto-detection."""
    import torch
    from ocr_data import Vocab
    from model import CRNN

    vocab = Vocab()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    use_stn = bool(ckpt.get("use_stn", False)) if isinstance(ckpt, dict) else False
    model = CRNN(vocab_size=vocab.size, use_stn=use_stn)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  CRNN loaded  (use_stn={use_stn}, {n_params/1e6:.2f}M params)")
    return model, vocab


def load_lm(lm_path: str):
    from ctc_lm_decode import CharNGramLM
    lm = CharNGramLM.load(lm_path)
    print(f"  LM loaded    (n={lm.n}, {len(lm.contexts)} contexts)")
    return lm


def preprocess_image(img_path: Path):
    """Load an image, grayscale + Otsu + resize to height 32."""
    import cv2
    import numpy as np
    from ocr_data import preprocess_image as _preprocess

    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    img = _preprocess(img, apply_otsu=True)
    return img


def infer_single(img_np, model, vocab, lm, device, alpha: float = 0.2,
                 beam_width: int = 20) -> dict:
    """Run both greedy and LM-fusion inference on a single preprocessed image.
    Returns dict with 'greedy' and 'lm_fused' prediction strings."""
    import torch
    from ctc_lm_decode import ctc_beam_search_with_lm

    # Convert to tensor (B=1, C=1, H=32, W)
    img_t = torch.from_numpy(img_np).float().unsqueeze(0).unsqueeze(0) / 255.0
    img_t = img_t.to(device)

    with torch.no_grad():
        log_probs = model(img_t)         # (T, B=1, V)

    # Greedy
    greedy_tokens = log_probs[:, 0, :].argmax(dim=-1).tolist()
    greedy_text = vocab.decode(greedy_tokens)

    # LM fusion (beam search)
    lm_text = ctc_beam_search_with_lm(
        log_probs[:, 0, :], vocab, lm=lm,
        beam_width=beam_width, alpha=alpha,
        blank_idx=vocab.blank_idx,
    )

    return {"greedy": greedy_text, "lm_fused": lm_text}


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


def _ensure_myanmar_font(cache_dir: Path) -> Path:
    """Return a local path to a Myanmar-capable TTF font.

    Looks in these locations in order:
      1. scripts/fonts/printed/*.ttf (if download_fonts.py has been run)
      2. <cache_dir>/NotoSansMyanmar-Regular.ttf (downloaded by this function)

    If neither exists, downloads Noto Sans Myanmar from Google Fonts' GitHub
    mirror on first call and caches it.
    """
    here = Path(__file__).resolve().parent

    # 1. Check local fonts/ (shipped with repo if user ran download_fonts.py)
    fonts_dir = here / "fonts" / "printed"
    if fonts_dir.exists():
        for ttf in sorted(fonts_dir.glob("*.ttf")):
            if "myanmar" in ttf.stem.lower() or "noto" in ttf.stem.lower():
                return ttf

    # 2. Check or download into cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    font_path = cache_dir / "NotoSansMyanmar-Regular.ttf"
    if font_path.exists():
        return font_path

    # Download Noto Sans Myanmar Regular from Google's GitHub mirror
    import urllib.request
    urls = [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/notosansmyanmar/NotoSansMyanmar%5Bwdth%2Cwght%5D.ttf",
        "https://raw.githubusercontent.com/notofonts/myanmar/main/fonts/NotoSansMyanmar/unhinted/variable-ttf/NotoSansMyanmar%5Bwdth%2Cwght%5D.ttf",
    ]
    for url in urls:
        try:
            print(f"  Downloading Noto Sans Myanmar for PNG rendering...")
            urllib.request.urlretrieve(url, font_path)
            return font_path
        except Exception as e:
            print(f"    (failed from {url}: {e})")
            continue

    raise RuntimeError(
        "Could not download a Myanmar font. Install one manually "
        "(e.g. Noto Sans Myanmar from https://fonts.google.com/noto/specimen/Noto+Sans+Myanmar) "
        "or run scripts/download_fonts.py, then rerun the demo."
    )


def visualize_predictions_multi(samples: list, title: str, out_path: Path,
                                 cache_dir: Path = Path("./hf_cache")) -> None:
    """Save a single PNG stacking multiple samples vertically.

    `samples` is a list of dicts with keys: 'img' (numpy array), 'truth' (str),
    and 'preds' (dict with 'greedy' and 'lm_fused' keys).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_path = _ensure_myanmar_font(cache_dir)
    font_manager.fontManager.addfont(str(font_path))
    my_font = font_manager.FontProperties(fname=str(font_path))

    n = len(samples)
    # Each sample uses 1 row for image + 1 row for text (3 lines)
    fig_height = 1.3 + 2.8 * n          # approx inches
    fig, axes = plt.subplots(2 * n, 1, figsize=(12, fig_height),
                              gridspec_kw={"height_ratios": [1, 2.5] * n})
    if n == 1:
        axes = [axes[0], axes[1]]

    fig.suptitle(title, fontsize=12, y=0.995)

    for i, sample in enumerate(samples):
        ax_img = axes[2 * i]
        ax_txt = axes[2 * i + 1]

        img = sample["img"]
        truth = sample["truth"]
        preds = sample["preds"]
        greedy_edits = levenshtein(preds["greedy"], truth)

        ax_img.imshow(img, cmap="gray", aspect="auto")
        ax_img.set_title(f"Sample {i+1}/{n}", fontsize=10, pad=2)
        ax_img.axis("off")

        ax_txt.axis("off")
        # Simplified display: truth + greedy prediction only
        lines = [
            f"Truth     : {truth}",
            f"Prediction: {preds['greedy']}   (edits = {greedy_edits})",
        ]
        for j, line in enumerate(lines):
            ax_txt.text(0.02, 0.85 - j * 0.35, line,
                        transform=ax_txt.transAxes,
                        fontproperties=my_font,
                        fontsize=11,
                        verticalalignment="top")

    plt.tight_layout(rect=[0, 0, 1, 0.98])

    # BytesIO workaround for Windows+matplotlib+PIL bug on Python 3.14
    import io
    import time
    out_path_abs = Path(out_path).resolve()
    out_path_abs.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Retry the file write on Windows where antivirus / file-system watchers
    # can transiently return EINVAL on back-to-back writes.
    png_bytes = buf.getvalue()
    last_err = None
    for attempt in range(5):
        try:
            with open(str(out_path_abs), "wb") as f:
                f.write(png_bytes)
            last_err = None
            break
        except OSError as e:
            last_err = e
            time.sleep(0.3 * (attempt + 1))
    if last_err is not None:
        # Fallback: write to a sibling temp name then rename
        temp = out_path_abs.with_suffix(".tmp.png")
        with open(str(temp), "wb") as f:
            f.write(png_bytes)
        temp.replace(out_path_abs)


def visualize_prediction(img_np, truth: str, preds: dict,
                          title: str, out_path: Path,
                          cache_dir: Path = Path("./hf_cache")) -> None:
    """Save a PNG showing the input image + ground truth + predictions.

    Uses matplotlib with a Noto Sans Myanmar font explicitly loaded from
    its file path (so the font definitely covers Myanmar codepoints even
    if the system doesn't have Myanmar fonts installed).
    """
    import matplotlib
    matplotlib.use("Agg")                # no interactive display needed
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # Load the Myanmar font directly from its TTF file
    font_path = _ensure_myanmar_font(cache_dir)
    font_manager.fontManager.addfont(str(font_path))
    my_font = font_manager.FontProperties(fname=str(font_path))

    greedy_edits = levenshtein(preds["greedy"], truth)
    lm_edits = levenshtein(preds["lm_fused"], truth)

    fig, (ax_img, ax_txt) = plt.subplots(
        2, 1, figsize=(12, 4),
        gridspec_kw={"height_ratios": [1, 3]},
    )

    # Top: show the input image (grayscale, 32px tall)
    ax_img.imshow(img_np, cmap="gray", aspect="auto")
    ax_img.set_title(title, fontsize=11)
    ax_img.axis("off")

    # Bottom: show truth + prediction (greedy only) as text
    ax_txt.axis("off")
    lines = [
        f"Truth     : {truth}",
        f"Prediction: {preds['greedy']}   (edits = {greedy_edits})",
    ]
    for i, line in enumerate(lines):
        ax_txt.text(0.02, 0.85 - i * 0.35, line,
                    transform=ax_txt.transAxes,
                    fontproperties=my_font,
                    fontsize=12,
                    verticalalignment="top")

    plt.tight_layout()

    import io
    import time
    out_path_abs = Path(out_path).resolve()
    out_path_abs.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    png_bytes = buf.getvalue()
    last_err = None
    for attempt in range(5):
        try:
            with open(str(out_path_abs), "wb") as f:
                f.write(png_bytes)
            last_err = None
            break
        except OSError as e:
            last_err = e
            time.sleep(0.3 * (attempt + 1))
    if last_err is not None:
        temp = out_path_abs.with_suffix(".tmp.png")
        with open(str(temp), "wb") as f:
            f.write(png_bytes)
        temp.replace(out_path_abs)


def _collect_samples(ds, model, vocab, lm, device, indices: list,
                      alpha: float, beam_width: int, label: str) -> list:
    """Shared helper: run inference on multiple samples and return list of
    dicts suitable for visualize_predictions_multi."""
    samples = []
    for i in indices:
        if i >= len(ds):
            continue
        img, truth = ds[i]
        truth = unicodedata.normalize("NFC", truth)
        preds = infer_single(img, model, vocab, lm, device,
                              alpha=alpha, beam_width=beam_width)
        g_edits = levenshtein(preds["greedy"], truth)
        l_edits = levenshtein(preds["lm_fused"], truth)
        print(f"  [{label} #{i}] truth_len={len(truth)}  greedy_edits={g_edits}  lm_edits={l_edits}")
        samples.append({"img": img, "truth": truth, "preds": preds})
    return samples


def demo_appen_samples(model, vocab, lm, device, out_dir: Path,
                        cache_dir: Path, indices: list,
                        alpha: float = 0.2, beam_width: int = 20) -> None:
    """Run inference on multiple Appen receipt samples and save one PNG."""
    from ocr_data import AppenLineDataset

    print(f"\n=== Appen receipt lines ===")
    try:
        ds = AppenLineDataset(split="train")
    except Exception as e:
        print(f"Could not load Appen data: {e}")
        print("Is the 01_appen_bills/ directory present in the parent folder?")
        return

    print(f"  {len(ds)} total; demoing indices {indices}")
    samples = _collect_samples(ds, model, vocab, lm, device, indices,
                                alpha, beam_width, label="Appen")
    if not samples:
        return

    out_path = out_dir / "sample_appen_receipts.png"
    visualize_predictions_multi(
        samples,
        title=f"Appen receipt lines (hybrid printed + handwritten) — "
              f"{len(samples)} samples from APPEN_TRAIN_SET",
        out_path=out_path,
        cache_dir=cache_dir,
    )
    print(f"  Saved visualization: {out_path}")


def demo_bhsd_samples(model, vocab, lm, device, out_dir: Path,
                       cache_dir: Path, indices: list,
                       alpha: float = 0.2, beam_width: int = 20) -> None:
    """Run inference on multiple BHSD handwritten samples and save one PNG."""
    try:
        from ocr_data import BHSDDataset, bhsd_writer_split
    except Exception as e:
        print(f"\n[BHSD demo skipped — import failed: {e}]")
        return

    print(f"\n=== BHSD handwritten sentences ===")
    try:
        train_writers, _ = bhsd_writer_split()
        ds = BHSDDataset(include_writers=train_writers, augment=False)
    except Exception as e:
        print(f"Could not load BHSD data: {e}")
        print("Is the 05_handwritten_sentences/ directory present in the parent folder?")
        return

    print(f"  {len(ds)} total; demoing indices {indices}")
    samples = _collect_samples(ds, model, vocab, lm, device, indices,
                                alpha, beam_width, label="BHSD")
    if not samples:
        return

    out_path = out_dir / "sample_bhsd_handwritten.png"
    visualize_predictions_multi(
        samples,
        title=f"BHSD handwritten Burmese sentences — {len(samples)} samples "
              f"(DatarrX/Burmese-Handwritten-Sentence-Dataset)",
        out_path=out_path,
        cache_dir=cache_dir,
    )
    print(f"  Saved visualization: {out_path}")


def demo_myocr_samples(model, vocab, lm, device, out_dir: Path,
                        cache_dir: Path, indices: list,
                        alpha: float = 0.2, beam_width: int = 20) -> None:
    """Run inference on multiple myOCR printed-Burmese samples and save one PNG.

    myOCR is pulled from HuggingFace (no gating needed). Validation split
    has 5,803 samples. Shows the model's printed-text strength (~0.97% CER
    reported in the paper writeup)."""
    try:
        from ocr_data import MyOCRDataset
    except Exception as e:
        print(f"\n[myOCR demo skipped — import failed: {e}]")
        return

    print(f"\n=== myOCR printed Burmese (val split) ===")
    try:
        ds = MyOCRDataset(split="validation", augment=False)
    except Exception as e:
        print(f"Could not load myOCR data: {e}")
        return

    print(f"  {len(ds)} total; demoing indices {indices}")
    samples = _collect_samples(ds, model, vocab, lm, device, indices,
                                alpha, beam_width, label="myOCR")
    if not samples:
        return

    out_path = out_dir / "sample_myocr_printed.png"
    visualize_predictions_multi(
        samples,
        title=f"myOCR printed Burmese — {len(samples)} samples from "
              f"chuuhtetnaing/myOCR validation split",
        out_path=out_path,
        cache_dir=cache_dir,
    )
    print(f"  Saved visualization: {out_path}")


def demo_nrc_samples(model, vocab, lm, device, out_dir: Path,
                      cache_dir: Path, indices: list,
                      alpha: float = 0.2, beam_width: int = 20) -> None:
    """Run inference on multiple NRC handwritten-date samples and save one PNG."""
    import os

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("\n[NRC demo skipped — no HF_TOKEN set]")
        print("  The NRC dataset is gated. To include this example, set the")
        print("  HF_TOKEN env var and agree to the dataset terms at:")
        print("  https://huggingface.co/datasets/PyaeLinn/myNRC-OCR_Sample-Dataset")
        return

    print(f"\n=== NRC handwritten Burmese dates ===")
    try:
        from ocr_data import NRCDataset
        ds = NRCDataset(token=hf_token, augment=False)
    except Exception as e:
        print(f"Could not load NRC data: {e}")
        return

    print(f"  {len(ds)} total; demoing indices {indices}")
    samples = _collect_samples(ds, model, vocab, lm, device, indices,
                                alpha, beam_width, label="NRC")
    if not samples:
        return

    out_path = out_dir / "sample_nrc_dates.png"
    visualize_predictions_multi(
        samples,
        title=f"NRC handwritten Burmese dates — {len(samples)} samples from "
              f"PyaeLinn/myNRC-OCR",
        out_path=out_path,
        cache_dir=cache_dir,
    )
    print(f"  Saved visualization: {out_path}")


def demo_custom_image(image_path: Path, model, vocab, lm, device,
                       out_dir: Path, cache_dir: Path,
                       alpha: float = 0.2, beam_width: int = 20):
    """Run inference on a single user-provided image + save visualization."""
    print(f"\nRunning inference on: {image_path}")
    img = preprocess_image(image_path)
    preds = infer_single(img, model, vocab, lm, device,
                          alpha=alpha, beam_width=beam_width)
    print("=" * 76)
    print(f"  Greedy CTC   : {preds['greedy']!r}")
    print(f"  LM fusion    : {preds['lm_fused']!r}   (recommended for receipts)")
    print("=" * 76)

    # No truth for user-supplied images; just show image + predictions
    out_path = out_dir / f"custom_{image_path.stem}.png"
    visualize_prediction(
        img, truth="(user-supplied image, no ground truth)",
        preds=preds,
        title=f"Custom image: {image_path.name}",
        out_path=out_path,
        cache_dir=cache_dir,
    )
    print(f"  Saved visualization: {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO,
                        help="HuggingFace repo ID for the model (default: %(default)s)")
    parser.add_argument("--cache-dir", default="./hf_cache",
                        help="Local cache for downloaded model files")
    parser.add_argument("--out-dir", default="./demo_output",
                        help="Where to save visualization PNGs (default: %(default)s)")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a single image to transcribe. If omitted, "
                             "runs on built-in Appen + NRC samples.")
    parser.add_argument("--appen-indices", type=str, default="5,6,7",
                        help="Comma-separated Appen sample indices. "
                             "Default 5,6,7 shows 3 mixed-style samples "
                             "(printed label + handwritten value).")
    parser.add_argument("--bhsd-indices", type=str, default="0,100,300,500,800",
                        help="Comma-separated BHSD sample indices. "
                             "Default shows 5 samples spread across writers.")
    parser.add_argument("--myocr-indices", type=str, default="0,100,500",
                        help="Comma-separated myOCR sample indices. Default: 3 samples.")
    parser.add_argument("--nrc-indices", type=str, default="0,500,1000",
                        help="Comma-separated NRC sample indices. Default: 3 samples.")
    parser.add_argument("--no-bhsd", action="store_true",
                        help="Skip the BHSD handwritten-sentence samples")
    parser.add_argument("--no-myocr", action="store_true",
                        help="Skip the myOCR printed-Burmese samples")
    parser.add_argument("--no-nrc", action="store_true",
                        help="Skip the NRC handwritten-date samples (gated — needs HF_TOKEN)")
    parser.add_argument("--alpha", type=float, default=0.2,
                        help="LM fusion weight (default: %(default)s)")
    parser.add_argument("--beam-width", type=int, default=20,
                        help="CTC beam width (default: %(default)s)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                        help="Device to run on (default: %(default)s)")
    args = parser.parse_args()

    print("=" * 76)
    print("yayshay Burmese receipt OCR — inference demo")
    print("=" * 76)

    # Step 1: download model + LM
    cache_dir = Path(args.cache_dir)
    ckpt_path, lm_path = download_model(args.hf_repo, cache_dir)

    # Step 2: load into memory
    print("\nLoading model into memory...")
    model, vocab = load_model(ckpt_path, args.device)
    lm = load_lm(lm_path)

    # Step 3: run demo
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.image:
        demo_custom_image(Path(args.image), model, vocab, lm, args.device,
                           out_dir=out_dir, cache_dir=cache_dir,
                           alpha=args.alpha, beam_width=args.beam_width)
    else:
        def _parse_indices(s: str) -> list:
            return [int(x) for x in s.split(",") if x.strip()]

        appen_idx = _parse_indices(args.appen_indices)
        bhsd_idx = _parse_indices(args.bhsd_indices)
        myocr_idx = _parse_indices(args.myocr_indices)
        nrc_idx = _parse_indices(args.nrc_indices)

        # 1. Appen receipt lines (hybrid printed + handwritten)
        #    Default indices 5,6,7 are curated mixed-style samples:
        #    No:KSK..., ပို့သူ:KSK..., လက်ခံသူ:Htay Aung
        demo_appen_samples(model, vocab, lm, args.device, out_dir=out_dir,
                            cache_dir=cache_dir, indices=appen_idx,
                            alpha=args.alpha, beam_width=args.beam_width)

        # 2. BHSD handwritten sentences (local, no gating)
        if not args.no_bhsd:
            demo_bhsd_samples(model, vocab, lm, args.device, out_dir=out_dir,
                               cache_dir=cache_dir, indices=bhsd_idx,
                               alpha=args.alpha, beam_width=args.beam_width)

        # 3. myOCR printed Burmese (pulled from HF, no gating)
        if not args.no_myocr:
            demo_myocr_samples(model, vocab, lm, args.device, out_dir=out_dir,
                                cache_dir=cache_dir, indices=myocr_idx,
                                alpha=args.alpha, beam_width=args.beam_width)

        # 4. NRC handwritten dates (gated, needs HF_TOKEN)
        if not args.no_nrc:
            demo_nrc_samples(model, vocab, lm, args.device, out_dir=out_dir,
                              cache_dir=cache_dir, indices=nrc_idx,
                              alpha=args.alpha, beam_width=args.beam_width)

    print("\nDone.")
    print(f"Visualizations saved in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
