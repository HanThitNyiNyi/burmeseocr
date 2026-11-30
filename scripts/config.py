"""
Central config for yayshay CRNN training and evaluation.
Paths, hyperparameters, and dataset split definitions in one place.
"""

from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent.parent

ALEXBEATSON_IMG_DIR  = ROOT / "02_printed_docs" / "cleaned" / "pic"
ALEXBEATSON_GT_DIR   = ROOT / "02_printed_docs" / "cleaned" / "gt"
APPEN_IMG_DIR        = ROOT / "01_appen_bills" / "images"
APPEN_LABELS_DIR     = ROOT / "01_appen_bills" / "labels"
HANDWRITING_DIR      = ROOT / "03_handwritten_chars" / "handwriting_chars"
SYNTHETIC_DIR        = ROOT / "04_synthetic"
BHSD_BASE_DIR        = ROOT / "05_handwritten_sentences" / "Burmese_Handwritten_Sentence_Dataset"
BHSD_LABELS_XLSX     = ROOT / "05_handwritten_sentences" / "BHSD_Sentence_Labels.xlsx"
BHSD_VAL_WRITERS_COUNT = 10        # hold out 10 random writers for BHSD val

VOCAB_PATH           = Path(__file__).resolve().parent / "vocab.json"
CHECKPOINT_DIR       = ROOT / "models" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Image preprocessing ----------
IMG_HEIGHT = 32                 # fixed, drives the CNN's pooling structure
MAX_IMG_WIDTH = 1024            # safety cap for batching (long doc lines ≈ 800)
MIN_IMG_WIDTH = 32              # minimum width after resize
STRIDE_FACTOR = 4               # CNN reduces width by this factor → lattice length = width / 4

# CTC needs T >= 2*label_length + 1. Labels longer than this get filtered.
# With MAX_IMG_WIDTH=1024, lattice T=256, max safe label ≈ 127 chars.
MAX_LABEL_LENGTH = 120

# ---------- Model (CRNN) ----------
CNN_OUT_CHANNELS = 512
LSTM_HIDDEN_SIZE = 256
LSTM_LAYERS = 2

# ---------- Training ----------
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
NUM_EPOCHS = 50
NUM_WORKERS = 2                 # DataLoader workers; 0 on Windows if issues
WEIGHT_DECAY = 1e-4

# ---------- Appen split (hard-coded for reproducibility) ----------
# Pick 2 receipts for training signal, 3 for held-out evaluation.
# These names must match files in APPEN_IMG_DIR/APPEN_LABELS_DIR.
APPEN_TRAIN_SET = {
    "MYANMAR_RECEIPT_051686",   # fully printed
    "MYANMAR_RECEIPT_051688",   # fully printed
}
APPEN_TEST_SET = {
    "MYANMAR_RECEIPT_051680",   # hybrid (printed template + handwritten)
    "MYANMAR_RECEIPT_051681",   # hybrid
    "MYANMAR_RECEIPT_051687",   # hybrid (crumpled)
}
# We train on printed Appen and test on hybrid Appen → measures how well our
# training generalizes to the handwriting-containing distribution.
