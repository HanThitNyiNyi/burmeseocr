"""
CRNN model for yayshay Burmese OCR.

Architecture family: Shi, Bai & Yao's CRNN (TPAMI 2017) — the same lineage as
ksithu's model. CNN extracts a horizontal feature sequence; BiLSTM adds
bidirectional context; a linear head produces per-position character scores
that CTC trains on.

Input  shape:  (B, 1, 32, W)       grayscale line images
CNN    output: (B, 512, 1, W/4)    (height collapsed to 1, width reduced 4×)
BiLSTM output: (B, W/4, 2H)        per-timestep contextual vectors (H = 256)
Head   output: (B, W/4, V)         raw logits over V = vocab size (168)
Log-softmax for CTC: (W/4, B, V)   seq-first layout for PyTorch's CTCLoss
"""

import io
import sys

import torch
import torch.nn as nn

# UTF-8 stdout on Windows
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from config import CNN_OUT_CHANNELS, LSTM_HIDDEN_SIZE, LSTM_LAYERS


def _conv_bn_relu(in_c: int, out_c: int, kernel_size=3, stride=1, padding=1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=kernel_size, stride=stride, padding=padding),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class CRNN(nn.Module):
    """CNN + BiLSTM + CTC-head for sequence recognition of line images.

    Optionally includes a Thin-Plate-Spline STN front-end (ASTER-style) that
    rectifies the input before the CNN sees it. Trained end-to-end via CTC
    loss — no separate rectification supervision.
    """

    def __init__(self, vocab_size: int,
                 cnn_out_channels: int = CNN_OUT_CHANNELS,
                 lstm_hidden: int = LSTM_HIDDEN_SIZE,
                 lstm_layers: int = LSTM_LAYERS,
                 dropout: float = 0.1,
                 use_stn: bool = False,
                 stn_control_points: int = 20):
        super().__init__()
        self.use_stn = use_stn
        if use_stn:
            from stn_tps import STN_TPS
            self.stn = STN_TPS(num_control_points=stn_control_points,
                                input_channels=1)
        else:
            self.stn = None

        # CNN — follows the Shi et al. CRNN pooling pattern.
        # Height path: 32 -> 16 -> 8 -> 4 -> 2 -> 1
        # Width path:  W  -> W/2 -> W/4 -> W/4 -> W/4 -> W/4
        self.cnn = nn.Sequential(
            _conv_bn_relu(1, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),                   # 16 × W/2

            _conv_bn_relu(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),                   # 8 × W/4

            _conv_bn_relu(128, 256),
            _conv_bn_relu(256, 256),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),         # 4 × W/4 (height only)

            _conv_bn_relu(256, 512),
            _conv_bn_relu(512, 512),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),         # 2 × W/4

            nn.Conv2d(512, cnn_out_channels, kernel_size=(2, 1),
                      stride=1, padding=0),                           # 1 × W/4
            nn.BatchNorm2d(cnn_out_channels),
            nn.ReLU(inplace=True),
        )

        self.rnn = nn.LSTM(
            input_size=cnn_out_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=False,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.head = nn.Linear(2 * lstm_hidden, vocab_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Returns log-probabilities for CTC loss.

        Args:
            images: (B, 1, H, W) with H=32
        Returns:
            log_probs: (T, B, vocab_size) where T = W/4
        """
        # Optional STN rectification — keeps input shape, un-warps the content
        if self.stn is not None:
            images = self.stn(images)

        # CNN → (B, C, 1, W/4)
        features = self.cnn(images)
        assert features.size(2) == 1, f"Expected height=1 after CNN, got {features.size(2)}"
        features = features.squeeze(2)                          # (B, C, W/4)

        # To RNN layout: (seq, batch, feat)
        features = features.permute(2, 0, 1)                    # (W/4, B, C)

        rnn_out, _ = self.rnn(features)                         # (W/4, B, 2H)
        logits = self.head(rnn_out)                             # (W/4, B, V)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        return log_probs


# --------------------------- quick CLI sanity check ---------------------------

if __name__ == "__main__":
    from ocr_data import Vocab

    vocab = Vocab()
    model = CRNN(vocab_size=vocab.size)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CRNN built. vocab_size={vocab.size}  params={n_params/1e6:.2f}M")

    # Forward a dummy batch
    dummy = torch.zeros(2, 1, 32, 320)
    out = model(dummy)
    print(f"Input shape:  {tuple(dummy.shape)}")
    print(f"Output shape: {tuple(out.shape)}   (T, B, V)   expected T=W/4=80")

    # Quick CTC loss check
    log_probs = out                                 # (T, B, V)
    targets = torch.tensor([3, 5, 7, 10, 2, 4, 8])
    input_lengths = torch.full((2,), out.size(0), dtype=torch.long)
    target_lengths = torch.tensor([3, 4])            # splits targets as [3,5,7] + [10,2,4,8]
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    loss = ctc(log_probs, targets, input_lengths, target_lengths)
    print(f"CTC loss on random init: {loss.item():.4f} (should be > 0 and finite)")
    print("OK.")
