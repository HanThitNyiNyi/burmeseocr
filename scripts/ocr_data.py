"""
PyTorch Datasets for yayshay CRNN training.

Three classes:
  - AlexbeatsonDataset:   9K printed Burmese line images with .gt.txt labels.
  - AppenLineDataset:     line-level crops extracted on-the-fly from Appen bills
                          using the LabelMe JSON bounding boxes.
  - CombinedOCRDataset:   concatenates multiple sources with per-source sampling
                          weights.

Each item returns: (image_tensor [1, H, W], text_label_string).

Preprocessing applied to every image:
  1. Load as grayscale
  2. (Optionally) Otsu threshold (binarize for CRNN input)
  3. Resize to height=IMG_HEIGHT preserving aspect ratio
  4. Pad or clip to MAX_IMG_WIDTH
  5. Normalize to [0, 1]

Labels are NFC-normalized and encoded to integer indices via vocab.json.
"""

import io
import json
import os
import sys
import unicodedata
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# UTF-8 stdout on Windows
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from config import (
    ALEXBEATSON_IMG_DIR, ALEXBEATSON_GT_DIR,
    APPEN_IMG_DIR, APPEN_LABELS_DIR,
    APPEN_TRAIN_SET, APPEN_TEST_SET,
    BHSD_BASE_DIR, BHSD_LABELS_XLSX, BHSD_VAL_WRITERS_COUNT,
    VOCAB_PATH,
    IMG_HEIGHT, MAX_IMG_WIDTH, MIN_IMG_WIDTH, MAX_LABEL_LENGTH,
)


# --------------------------- vocab ---------------------------

class Vocab:
    """Thin wrapper around vocab.json for encoding/decoding."""

    def __init__(self, path: Path = VOCAB_PATH):
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        self.char_to_idx = data["char_to_idx"]
        self.idx_to_char = {int(k): v for k, v in data["idx_to_char"].items()}
        self.size = data["size"]
        self.blank_idx = 0

    def encode(self, text: str) -> List[int]:
        """Text -> list of integer indices. Unknown chars are silently skipped."""
        text = unicodedata.normalize("NFC", text).replace("​", "").replace("‌", "")
        return [self.char_to_idx[ch] for ch in text if ch in self.char_to_idx]

    def decode(self, indices: List[int]) -> str:
        """Collapse CTC output: merge consecutive duplicates, remove blanks."""
        out = []
        prev = -1
        for i in indices:
            if i != prev and i != self.blank_idx:
                out.append(self.idx_to_char.get(i, ""))
            prev = i
        return "".join(out)


# --------------------------- preprocessing ---------------------------

def preprocess_image(
    img: np.ndarray,
    height: int = IMG_HEIGHT,
    max_width: int = MAX_IMG_WIDTH,
    min_width: int = MIN_IMG_WIDTH,
    apply_otsu: bool = True,
) -> np.ndarray:
    """Preprocess one line image: grayscale → (Otsu) → resize-to-height → width-clamp.

    Returns a uint8 image of shape (height, target_width). Does NOT add a
    channel dim — the dataset does that.
    """
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if apply_otsu:
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    h, w = img.shape
    scale = height / h
    new_w = int(round(w * scale))
    new_w = max(min_width, min(max_width, new_w))
    img = cv2.resize(img, (new_w, height), interpolation=cv2.INTER_LINEAR)

    return img


# --------------------------- training augmentation ---------------------------

def _build_augmenter():
    """Build Albumentations pipeline for training data augmentation.

    Returns None if albumentations isn't installed (augmentation becomes a no-op).
    Augmentations are conservative to preserve Burmese character readability:
      - rotation ±3°  (Burmese is rotation-sensitive)
      - small perspective  (phone-angle receipts)
      - mild blur & noise  (phone camera quality)
      - brightness/contrast jitter  (thermal paper fade)
      - small cutouts  (crumple/tear simulation)

    Applied BEFORE Otsu threshold so we augment the real pixel distribution.
    """
    try:
        import albumentations as A
        return A.Compose([
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=0.5),
                A.MotionBlur(blur_limit=5, p=0.5),
            ], p=0.3),
            A.GaussNoise(p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.Rotate(limit=3, p=0.3, border_mode=cv2.BORDER_REPLICATE),
            A.Perspective(scale=(0.02, 0.05), p=0.2),
            A.CoarseDropout(
                num_holes_range=(1, 3),
                hole_height_range=(2, 6),
                hole_width_range=(5, 20),
                p=0.2,
            ),
        ])
    except ImportError:
        return None


_AUGMENTER = None  # lazy-built on first use


def augment_image(img: np.ndarray) -> np.ndarray:
    """Apply training-time augmentation. No-op if albumentations not installed."""
    global _AUGMENTER
    if _AUGMENTER is None:
        _AUGMENTER = _build_augmenter()
    if _AUGMENTER is None:
        return img
    # Albumentations expects HxWxC or HxW
    result = _AUGMENTER(image=img)
    return result["image"]


def pad_to_width(img: np.ndarray, target_width: int, fill: int = 255) -> np.ndarray:
    """Right-pad a (H, W) uint8 image to target_width with `fill` (default white)."""
    h, w = img.shape
    if w >= target_width:
        return img[:, :target_width]
    pad = np.full((h, target_width - w), fill, dtype=np.uint8)
    return np.concatenate([img, pad], axis=1)


# --------------------------- Alexbeatson dataset ---------------------------

class AlexbeatsonDataset(Dataset):
    """Loads paired (pic/<name>.png, gt/<name>.gt.txt) from alexbeatson cleaned."""

    def __init__(self, img_dir: Path = ALEXBEATSON_IMG_DIR,
                 gt_dir: Path = ALEXBEATSON_GT_DIR,
                 limit: int = None,
                 apply_otsu: bool = True,
                 augment: bool = False):
        self.img_dir = Path(img_dir)
        self.gt_dir = Path(gt_dir)
        self.apply_otsu = apply_otsu
        self.augment = augment

        # Collect all basenames that have both image and label present
        pic_stems = {p.stem for p in self.img_dir.glob("*.png")}
        gt_stems = {p.name.replace(".gt.txt", "") for p in self.gt_dir.glob("*.gt.txt")}
        common = sorted(pic_stems & gt_stems)
        if limit:
            common = common[:limit]
        self.stems = common

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, str]:
        stem = self.stems[idx]
        img = cv2.imread(str(self.img_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not load {stem}.png")
        gt_text = (self.gt_dir / f"{stem}.gt.txt").read_text(encoding="utf-8").strip()
        if self.augment:
            img = augment_image(img)
        img = preprocess_image(img, apply_otsu=self.apply_otsu)
        return img, gt_text


# --------------------------- Appen line dataset ---------------------------

def _clip_bbox(bbox, w, h):
    x1 = max(0, min(int(bbox[0][0]), w - 1))
    y1 = max(0, min(int(bbox[0][1]), h - 1))
    x2 = max(0, min(int(bbox[1][0]), w))
    y2 = max(0, min(int(bbox[1][1]), h))
    if x2 <= x1: x2 = min(w, x1 + 1)
    if y2 <= y1: y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


class AppenLineDataset(Dataset):
    """Crops line-level regions from Appen receipts using LabelMe JSON bboxes."""

    def __init__(self, img_dir: Path = APPEN_IMG_DIR,
                 labels_dir: Path = APPEN_LABELS_DIR,
                 split: str = "train",
                 apply_otsu: bool = True):
        self.img_dir = Path(img_dir)
        self.labels_dir = Path(labels_dir)
        self.apply_otsu = apply_otsu

        if split == "train":
            allowed = APPEN_TRAIN_SET
        elif split == "test":
            allowed = APPEN_TEST_SET
        else:
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")

        # Enumerate every labeled line region across allowed receipts.
        self.items = []  # list of (image_path, bbox, label)
        for label_path in sorted(self.labels_dir.glob("*.json")):
            if label_path.stem not in allowed:
                continue
            img_path = self.img_dir / f"{label_path.stem}.jpg"
            if not img_path.exists():
                continue
            with label_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            for shape in data.get("shapes", []):
                if shape.get("shape_type") != "rectangle":
                    continue
                label = unicodedata.normalize("NFC", shape.get("label", ""))
                if not label:
                    continue
                self.items.append((img_path, shape["points"], label))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, str]:
        img_path, bbox, label = self.items[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        x1, y1, x2, y2 = _clip_bbox(bbox, w, h)
        crop = img[y1:y2, x1:x2]
        crop = preprocess_image(crop, apply_otsu=self.apply_otsu)
        return crop, label


# --------------------------- BHSD dataset ---------------------------

class BHSDDataset(Dataset):
    """Burmese Handwritten Sentence Dataset (DatarrX/BHSD).

    Walks writer / coverage folders, pairs filenames (NAT01.png, 1.png) with
    their Burmese text labels from BHSD_Sentence_Labels.xlsx.

    File naming conventions:
      - Writer* folders:   '{CAT}{NN}.png' where CAT ∈ {NAT, RARE, NONCE}
                           e.g. 'NAT01.png' → label id 'NAT_001'
      - Coverage* folders: '{NN}.png'  (supplementary coverage sentences)
                           e.g. '3.png' → label id 'SUP_003'

    Supports writer-based split for honest generalization eval.
    """

    def __init__(self, base_dir: Path = BHSD_BASE_DIR,
                 labels_xlsx: Path = BHSD_LABELS_XLSX,
                 include_writers=None,       # iterable of folder names to include
                 exclude_writers=None,       # iterable of folder names to exclude
                 apply_otsu: bool = True,
                 augment: bool = False):
        self.base_dir = Path(base_dir)
        self.apply_otsu = apply_otsu
        self.augment = augment
        self.labels = self._load_labels(labels_xlsx)

        include_set = set(include_writers) if include_writers is not None else None
        exclude_set = set(exclude_writers) if exclude_writers else set()

        self.items = []  # list of (img_path, label_text, writer_name)
        for folder in sorted(self.base_dir.iterdir()):
            if not folder.is_dir():
                continue
            if include_set is not None and folder.name not in include_set:
                continue
            if folder.name in exclude_set:
                continue
            is_coverage = folder.name.startswith("Coverage")
            for img_path in sorted(folder.glob("*.png")):
                label_id = self._filename_to_label_id(img_path.name, is_coverage)
                if label_id is None or label_id not in self.labels:
                    continue
                self.items.append((img_path, self.labels[label_id], folder.name))

    @staticmethod
    def _load_labels(xlsx_path: Path) -> dict:
        """Return {label_id: NFC-normalized text}."""
        import openpyxl   # local import to keep base datasets importable without it
        wb = openpyxl.load_workbook(xlsx_path)
        ws = wb.active
        labels = {}
        for row in ws.iter_rows(values_only=True):
            if row and row[0] and isinstance(row[0], str) and "_" in row[0]:
                lid, text, _cat = row[0], row[1], row[2] if len(row) >= 3 else None
                if text:
                    labels[lid] = unicodedata.normalize("NFC", str(text))
        return labels

    @staticmethod
    def _filename_to_label_id(fname: str, is_coverage: bool):
        """Convert a filename to the xlsx label id, or None if unparseable."""
        stem = fname[:-4] if fname.endswith(".png") else fname
        if is_coverage:
            try:
                return f"SUP_{int(stem):03d}"
            except ValueError:
                return None
        # Writer file: split prefix letters from digits
        i = 0
        while i < len(stem) and stem[i].isalpha():
            i += 1
        prefix = stem[:i]
        try:
            return f"{prefix}_{int(stem[i:]):03d}"
        except (ValueError, IndexError):
            return None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, str]:
        img_path, label, _writer = self.items[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not load {img_path}")
        if self.augment:
            img = augment_image(img)
        img = preprocess_image(img, apply_otsu=self.apply_otsu)
        return img, label


def bhsd_writer_split(seed: int = 42, val_count: int = BHSD_VAL_WRITERS_COUNT):
    """Return (train_writers_set, val_writers_set) for BHSD.

    Splits the 54 Writer* folders randomly (seeded). All Coverage* folders
    go to train by default since they're bonus data from a subset of the
    same writers — using them in val would cause writer leakage.
    """
    import random as _random
    all_folders = sorted(
        p.name for p in BHSD_BASE_DIR.iterdir()
        if p.is_dir()
    )
    writers = sorted(f for f in all_folders if f.startswith("Writer"))
    coverage = sorted(f for f in all_folders if f.startswith("Coverage"))

    rng = _random.Random(seed)
    shuffled = writers[:]
    rng.shuffle(shuffled)
    val_writers = set(shuffled[:val_count])
    train_writers = set(shuffled[val_count:]) | set(coverage)
    return train_writers, val_writers


# --------------------------- Collate function ---------------------------

def ctc_collate(batch: List[Tuple[np.ndarray, str]], vocab: Vocab,
                max_width: int = MAX_IMG_WIDTH):
    """Pack a batch for CTC loss training.

    Adaptive width: pads all images in this batch to the SAME width (the max
    width in the batch, capped at max_width). This keeps the lattice length
    tight to the real content instead of always padding to the global cap.

    Returns:
      images:         float tensor (B, 1, H, padded_width)
      targets:        int tensor, concatenated label indices for all batch items
      target_lengths: int tensor (B,), each item's label length
      input_lengths:  int tensor (B,), each item's lattice length
      raw_labels:     list[str] (for logging/debug)
    """
    if not batch:
        raise ValueError("Empty batch")

    # Determine batch width — max of this batch's image widths, capped.
    widths = [img.shape[1] for img, _ in batch]
    padded_width = min(max(widths), max_width)
    # Round up to multiple of 4 so stride math is exact.
    if padded_width % 4 != 0:
        padded_width = ((padded_width + 3) // 4) * 4

    images = []
    all_targets = []
    target_lengths = []
    input_lengths = []
    raw_labels = []

    for img, label in batch:
        img_padded = pad_to_width(img, padded_width)
        images.append(img_padded.astype(np.float32) / 255.0)
        encoded = vocab.encode(label)
        all_targets.extend(encoded)
        target_lengths.append(len(encoded))
        input_lengths.append(padded_width // 4)
        raw_labels.append(label)

    images = torch.tensor(np.stack(images), dtype=torch.float32).unsqueeze(1)
    targets = (torch.tensor(all_targets, dtype=torch.long)
               if all_targets else torch.zeros((0,), dtype=torch.long))
    target_lengths = torch.tensor(target_lengths, dtype=torch.long)
    input_lengths = torch.tensor(input_lengths, dtype=torch.long)
    return images, targets, target_lengths, input_lengths, raw_labels


# --------------------------- Synthetic receipts dataset ---------------------------

class SyntheticReceiptsDataset(Dataset):
    """Loads previously-generated synthetic receipt lines.

    Expects a folder layout like what synthetic_receipts.py writes:
        <root>/img/0000001.png
        <root>/img/0000002.png
        ...
        <root>/index.json      # list of {filename, text, meta}

    Returns (preprocessed_image, text_label).
    """

    def __init__(self, root: Path, apply_otsu: bool = True, augment: bool = False):
        self.root = Path(root)
        self.img_dir = self.root / "img"
        self.apply_otsu = apply_otsu
        self.augment = augment
        index_path = self.root / "index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"No index.json in {self.root}")
        with index_path.open("r", encoding="utf-8") as f:
            self.entries = json.load(f)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, str]:
        entry = self.entries[idx]
        img = cv2.imread(str(self.img_dir / entry["filename"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not load {entry['filename']}")
        label = unicodedata.normalize("NFC", entry["text"])
        if self.augment:
            img = augment_image(img)
        img = preprocess_image(img, apply_otsu=self.apply_otsu)
        return img, label


# --------------------------- NRC dataset ---------------------------

class NRCDataset(Dataset):
    """Handwritten Myanmar NRC (birthday-field) images from HF hub.

    Source: PyaeLinn/myNRC-OCR_Sample-Dataset (9,661 handwritten date strips).
    Labels are Burmese-digit dates like 'ဒ ၃.၆.၁၉၉၅'.

    Requires HF_TOKEN env var (dataset is gated).

    At first use, HF caches the dataset to ~/.cache/huggingface/.
    Subsequent accesses are fast (parquet-backed).
    """

    def __init__(self, hf_name: str = "PyaeLinn/myNRC-OCR_Sample-Dataset",
                 token: str = None, augment: bool = False):
        from datasets import load_dataset
        from huggingface_hub import hf_hub_download

        token = token or os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("NRCDataset requires HF_TOKEN env var (gated dataset)")

        self.ds = load_dataset(hf_name, token=token)["train"]
        label_path = hf_hub_download(hf_name, "label.txt",
                                      repo_type="dataset", token=token)
        with open(label_path, encoding="utf-8") as f:
            raw = [l.rstrip("\n") for l in f if l.strip()]
        # label.txt format: <path>\t<label>  OR  <path>  <label>
        self.labels = []
        for line in raw:
            parts = line.split("\t")
            if len(parts) != 2:
                parts = line.rsplit(None, 1)
            if len(parts) == 2:
                self.labels.append(unicodedata.normalize("NFC", parts[1].strip()))
            else:
                self.labels.append("")  # placeholder, will skip
        self.augment = augment
        self._n = min(len(self.ds), len(self.labels))

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, str]:
        img_pil = self.ds[idx]["image"]
        img = np.array(img_pil.convert("L"))
        label = self.labels[idx]
        if self.augment:
            img = augment_image(img)
        img = preprocess_image(img, apply_otsu=True)
        return img, label


# --------------------------- myOCR (LULab) dataset ---------------------------

class MyOCRDataset(Dataset):
    """chuuhtetnaing/myOCR — 23.9K printed Myanmar line images from mixed book
    + press sources (MasterpieceUniType, Press, Myanmar newspapers, etc.).

    This is the preprocessed HuggingFace fork of LULab/myOCR with actual PIL
    images (the original LULab version only stored image-path strings).

    Columns: {'image': PIL.Image, 'text': str with space-delimited words}.
    Dataset is PUBLIC (CC-BY-NC-SA-4.0) — no HF token needed.
    """

    def __init__(self, hf_name: str = "chuuhtetnaing/myOCR",
                 split: str = "train", augment: bool = False):
        from datasets import load_dataset
        self.ds = load_dataset(hf_name, split=split)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, str]:
        sample = self.ds[idx]
        img = np.array(sample["image"].convert("L"))
        label = unicodedata.normalize("NFC", sample["text"])
        if self.augment:
            img = augment_image(img)
        img = preprocess_image(img, apply_otsu=True)
        return img, label


# --------------------------- Mixed training set ---------------------------

def make_mixed_training_set(
    seed: int = 42,
    val_frac_alex: float = 0.1,
    val_writers_count: int = BHSD_VAL_WRITERS_COUNT,
    alex_limit: int = None,
    printed_mix_weight: float = 0.5,
    handwritten_mix_weight: float = 0.5,
    synthetic_mix_weight: float = 0.0,
    synthetic_root: "Path | None" = None,
    nrc_mix_weight: float = 0.0,              # NEW — 0.0 disables NRC stream
    nrc_token: str = None,                    # HF token (falls back to $HF_TOKEN)
    myocr_mix_weight: float = 0.0,            # NEW — 0.0 disables myOCR stream
    appen_mix_weight: float = 0.0,            # NEW — 0.0 disables Appen-train stream
    augment: bool = True,
):
    """Build training + val + test sets for the mixed printed+handwritten run.

    Returns:
        train_dataset  (ConcatDataset of alex_train + bhsd_train)
        train_sampler  (WeightedRandomSampler giving ~50/50 printed/handwritten)
        val_sets       dict of {
                          "alexbeatson": Subset,     # printed-domain val
                          "bhsd":        BHSDDataset, # handwriting-domain val
                       }
        test_set       AppenLineDataset(split="test")  # real receipts, held out

    Design notes:
      - alexbeatson is split 90/10 by image (random, seeded).
      - BHSD is split by writer (10 writers held out) to prevent writer-identity
        leakage. Coverage folders go to train.
      - Weighted sampling makes each training batch roughly 50/50 printed vs
        handwritten by expected composition. Equivalent to oversampling BHSD
        ~3× relative to alexbeatson (since there's ~3× more alexbeatson data).
    """
    import random as _random
    from torch.utils.data import ConcatDataset, Subset, WeightedRandomSampler

    # --- alexbeatson split
    # Note: a single AlexbeatsonDataset instance with augment=True would also
    # augment val data (bad). So we build TWO instances — one with augment,
    # one without — and index into them separately.
    alex_all_train = AlexbeatsonDataset(limit=alex_limit, augment=augment)
    alex_all_val   = AlexbeatsonDataset(limit=alex_limit, augment=False)
    rng = _random.Random(seed)
    idxs = list(range(len(alex_all_train)))
    rng.shuffle(idxs)
    n_val = max(1, int(round(len(alex_all_train) * val_frac_alex)))
    alex_val_idxs = sorted(idxs[:n_val])
    alex_train_idxs = sorted(idxs[n_val:])
    alex_train = Subset(alex_all_train, alex_train_idxs)   # augmented
    alex_val = Subset(alex_all_val, alex_val_idxs)          # NOT augmented

    # --- BHSD split (by writer)
    train_writers, val_writers = bhsd_writer_split(seed=seed, val_count=val_writers_count)
    bhsd_train = BHSDDataset(include_writers=train_writers, augment=augment)
    bhsd_val   = BHSDDataset(include_writers=val_writers, augment=False)

    # --- Optional synthetic receipts
    synth_train = None
    if synthetic_mix_weight > 0 and synthetic_root is not None:
        synth_train = SyntheticReceiptsDataset(
            root=synthetic_root, apply_otsu=True, augment=augment,
        )
        print(f"[mix] synthetic receipts: {len(synth_train)} samples")

    # --- Optional NRC handwritten date strips
    nrc_train = None
    if nrc_mix_weight > 0:
        nrc_train = NRCDataset(token=nrc_token, augment=augment)
        print(f"[mix] NRC handwritten dates: {len(nrc_train)} samples")

    # --- Optional LULab myOCR printed-Myanmar lines
    myocr_train = None
    if myocr_mix_weight > 0:
        myocr_train = MyOCRDataset(split="train", augment=augment)
        print(f"[mix] myOCR (LULab) printed lines: {len(myocr_train)} samples")

    # --- Optional Appen train split (small — ~42 receipt lines)
    appen_train = None
    if appen_mix_weight > 0:
        appen_train = AppenLineDataset(split="train")
        print(f"[mix] Appen receipts (train): {len(appen_train)} samples")

    # --- Concat + weighted sampler
    datasets_list = [alex_train, bhsd_train]
    weights = (
        [printed_mix_weight / len(alex_train)] * len(alex_train)
        + [handwritten_mix_weight / len(bhsd_train)] * len(bhsd_train)
    )

    if synth_train is not None:
        datasets_list.append(synth_train)
        weights += [synthetic_mix_weight / len(synth_train)] * len(synth_train)

    if nrc_train is not None:
        datasets_list.append(nrc_train)
        weights += [nrc_mix_weight / len(nrc_train)] * len(nrc_train)

    if myocr_train is not None:
        datasets_list.append(myocr_train)
        weights += [myocr_mix_weight / len(myocr_train)] * len(myocr_train)

    if appen_train is not None:
        datasets_list.append(appen_train)
        weights += [appen_mix_weight / len(appen_train)] * len(appen_train)

    train_dataset = ConcatDataset(datasets_list)
    total_per_epoch = sum(len(d) for d in datasets_list)
    sampler = WeightedRandomSampler(weights, num_samples=total_per_epoch,
                                    replacement=True)

    val_sets = {"alexbeatson": alex_val, "bhsd": bhsd_val}
    test_set = AppenLineDataset(split="test")
    return train_dataset, sampler, val_sets, test_set


# --------------------------- quick CLI sanity check ---------------------------

def _print_sample(ds: Dataset, name: str, n: int = 3) -> None:
    print(f"\n=== {name}: len={len(ds)} ===")
    if len(ds) == 0:
        return
    for i in range(min(n, len(ds))):
        img, label = ds[i]
        preview = label[:60] + ("..." if len(label) > 60 else "")
        print(f"  [{i}] image shape={img.shape}  label(len={len(label)})={preview!r}")


if __name__ == "__main__":
    print("Smoke testing dataset loaders...")

    alex = AlexbeatsonDataset(limit=50)
    _print_sample(alex, "AlexbeatsonDataset (limit=50)")

    appen_train = AppenLineDataset(split="train")
    _print_sample(appen_train, "AppenLineDataset (train)")
    appen_test = AppenLineDataset(split="test")
    _print_sample(appen_test, "AppenLineDataset (test)")

    train_writers, val_writers = bhsd_writer_split()
    print(f"\n=== BHSD writer split === train_writers={len(train_writers)}  val_writers={len(val_writers)}")
    print(f"  val_writers: {sorted(val_writers)}")

    bhsd_train = BHSDDataset(include_writers=train_writers)
    _print_sample(bhsd_train, "BHSDDataset (train writers)")
    bhsd_val = BHSDDataset(include_writers=val_writers)
    _print_sample(bhsd_val, "BHSDDataset (val writers)")

    print("\n=== Mixed training set helper ===")
    train_ds, sampler, val_sets, test_set = make_mixed_training_set()
    print(f"  train (concat): {len(train_ds)}  "
          f"(alex≈{len(val_sets['alexbeatson'])*9} + bhsd≈{len(bhsd_train)})")
    print(f"  val_sets[alexbeatson]: {len(val_sets['alexbeatson'])}")
    print(f"  val_sets[bhsd]:        {len(val_sets['bhsd'])}")
    print(f"  test_set (Appen):      {len(test_set)}")

    print("\nTesting ctc_collate on a 4-item batch from alexbeatson...")
    vocab = Vocab()
    print(f"  vocab size: {vocab.size}")
    sample = [alex[i] for i in range(4)]
    imgs, targets, tgt_lens, inp_lens, raw_labels = ctc_collate(sample, vocab)
    print(f"  images:         {imgs.shape}  dtype={imgs.dtype}")
    print(f"  targets:        {targets.shape}  (sum={targets.numel()})")
    print(f"  target_lengths: {tgt_lens.tolist()}")
    print(f"  input_lengths:  {inp_lens.tolist()}")
    print(f"  sample labels:  {[s[:40] for s in raw_labels]}")

    print("\nTesting ctc_collate on a 4-item batch from BHSD...")
    bsample = [bhsd_train[i] for i in range(4)]
    imgs, targets, tgt_lens, inp_lens, raw_labels = ctc_collate(bsample, vocab)
    print(f"  images:         {imgs.shape}")
    print(f"  target_lengths: {tgt_lens.tolist()}")
    print(f"  sample labels:  {[s[:40] for s in raw_labels]}")

    print("\nOK.")
