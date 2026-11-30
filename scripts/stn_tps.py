"""
stn_tps.py

Thin-Plate-Spline Spatial Transformer Network for OCR rectification.

Inspired by ASTER (Shi et al. 2019) and RARE (Shi et al. 2016). The STN sits
between the input image and the CRNN backbone, learning to geometrically
"un-warp" curved / skewed / perspective-distorted text so the downstream
sequence recognizer sees axis-aligned input.

Architecture:
    input (B, 1, H, W)
         ↓
    LocalizationNetwork (small CNN → 2K control-point coordinates)
         ↓
    TPSGridGenerator (computes TPS transformation from control points)
         ↓
    F.grid_sample (differentiable bilinear sampling)
         ↓
    rectified (B, 1, H, W)   ← fed to CRNN

Trained end-to-end — no separate supervision for the rectification; the STN
learns whatever warp minimizes downstream CTC loss on the rectified image.

References:
    Jaderberg et al. 2015 — "Spatial Transformer Networks" (NeurIPS 2015)
    Shi et al. 2016 — "Robust Scene Text Recognition with Automatic
                       Rectification" (RARE, CVPR 2016)
    Shi et al. 2019 — "ASTER: An Attentional Scene Text Recognizer with
                       Flexible Rectification" (TPAMI 2019)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalizationNetwork(nn.Module):
    """Small CNN that predicts 2K control-point (x,y) coordinates.

    Output is K control points in a 2-row arrangement — K/2 points on the
    top text boundary, K/2 on the bottom. Coordinates are normalized to [-1, 1]
    (grid_sample convention).
    """

    def __init__(self, num_control_points: int = 20, input_channels: int = 1):
        super().__init__()
        assert num_control_points % 2 == 0, "K must be even (top + bottom)"
        self.K = num_control_points

        # Small CNN — doesn't need to be big since the task is "identify text
        # corners," not full recognition.
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                                          # H/2 × W/2
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                                          # H/4 × W/4
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                                          # H/8 × W/8
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),                                     # 1×1
        )

        # FC: 512 → 2K coordinates
        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, 2 * self.K)

        self._init_output_layer_as_identity()

    def _init_output_layer_as_identity(self) -> None:
        """Initialize FC2 so the output control points match the target grid
        positions. This means on step 1 the STN acts as an identity transform —
        no distortion. Gradients then adjust the warp from there.

        Target positions: top row at y = -1 + margin, bottom row at y = 1 - margin.
        x-coordinates spaced evenly across [-1, 1].
        """
        margin = 0.1
        K_half = self.K // 2
        xs = np.linspace(-1.0 + margin, 1.0 - margin, K_half)
        top = np.stack([xs, np.full(K_half, -1.0 + margin)], axis=1)       # (K/2, 2)
        bot = np.stack([xs, np.full(K_half,  1.0 - margin)], axis=1)
        init_points = np.concatenate([top, bot], axis=0).astype(np.float32)  # (K, 2)

        self.fc2.weight.data.zero_()
        self.fc2.bias.data = torch.from_numpy(init_points.flatten())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return (B, K, 2) tensor of predicted control points."""
        B = x.size(0)
        feat = self.conv(x).view(B, -1)                                    # (B, 512)
        feat = F.relu(self.fc1(feat))
        pts = torch.tanh(self.fc2(feat))                                    # (B, 2K) in [-1, 1]
        return pts.view(B, self.K, 2)                                       # (B, K, 2)


class TPSGridGenerator(nn.Module):
    """Given predicted source control points, compute the sampling grid
    that warps them to a canonical rectangular target.

    Output grid dimensions match the input dimensions (preserves variable-width
    inputs for downstream CTC). UP_pixels is cached per unique (H, W) seen.
    """

    def __init__(self, num_control_points: int = 20):
        super().__init__()
        self.K = num_control_points

        # Target control points — fixed arrangement in normalized [-1, 1] coords
        margin = 0.1
        K_half = self.K // 2
        xs = np.linspace(-1.0 + margin, 1.0 - margin, K_half)
        top = np.stack([xs, np.full(K_half, -1.0 + margin)], axis=1)
        bot = np.stack([xs, np.full(K_half,  1.0 - margin)], axis=1)
        target_pts = np.concatenate([top, bot], axis=0).astype(np.float32)   # (K, 2)
        self.register_buffer("target_pts", torch.from_numpy(target_pts))

        # Precompute L_inv (depends only on target points)
        L_inv = self._build_L_inverse(target_pts)
        self.register_buffer("L_inv", torch.from_numpy(L_inv))

        # UP_pixels cache per (H, W) — built lazily on first forward with that size
        self._up_cache: dict = {}

    @staticmethod
    def _tps_kernel(r_sq: np.ndarray) -> np.ndarray:
        """U(r) = r² * log(r²). Safe for r=0."""
        eps = 1e-10
        return r_sq * np.log(r_sq + eps)

    def _build_L_inverse(self, target_pts: np.ndarray) -> np.ndarray:
        K = self.K
        diff = target_pts[:, None, :] - target_pts[None, :, :]
        r_sq = (diff ** 2).sum(axis=-1)
        K_mat = self._tps_kernel(r_sq)
        P_mat = np.concatenate([np.ones((K, 1), dtype=np.float32), target_pts], axis=1)
        L = np.zeros((K + 3, K + 3), dtype=np.float32)
        L[:K, :K] = K_mat
        L[:K, K:] = P_mat
        L[K:, :K] = P_mat.T
        return np.linalg.inv(L).astype(np.float32)

    def _get_up_pixels(self, H: int, W: int, device, dtype) -> torch.Tensor:
        """Return (H*W, K+3) UP_pixels tensor, caching per (H, W)."""
        key = (H, W, str(device))
        if key not in self._up_cache:
            ys = np.linspace(-1.0, 1.0, H)
            xs = np.linspace(-1.0, 1.0, W)
            yy, xx = np.meshgrid(ys, xs, indexing="ij")
            pixels = np.stack([xx.flatten(), yy.flatten()], axis=1).astype(np.float32)  # (H*W, 2)
            tgt = self.target_pts.cpu().numpy()
            diff = pixels[:, None, :] - tgt[None, :, :]
            r_sq = (diff ** 2).sum(axis=-1)
            U_pixels = self._tps_kernel(r_sq).astype(np.float32)
            P_pixels = np.concatenate([np.ones((pixels.shape[0], 1), dtype=np.float32), pixels], axis=1)
            UP = np.concatenate([U_pixels, P_pixels], axis=1)                            # (H*W, K+3)
            self._up_cache[key] = torch.from_numpy(UP).to(device=device, dtype=dtype)
        return self._up_cache[key]

    def forward(self, source_pts: torch.Tensor, output_h: int, output_w: int) -> torch.Tensor:
        """
        Args:
            source_pts: (B, K, 2) predicted source control points
            output_h, output_w: dimensions of the rectified output

        Returns:
            grid: (B, H_out, W_out, 2) for F.grid_sample
        """
        B = source_pts.size(0)
        # RHS: Y = [source_pts; 0_{3x2}]
        zeros = torch.zeros(B, 3, 2, device=source_pts.device, dtype=source_pts.dtype)
        Y = torch.cat([source_pts, zeros], dim=1)                                        # (B, K+3, 2)
        # Solve: W_A = L_inv @ Y
        W_A = torch.bmm(self.L_inv.unsqueeze(0).expand(B, -1, -1), Y)                    # (B, K+3, 2)
        # Sample coords for every output pixel
        up = self._get_up_pixels(output_h, output_w,
                                  source_pts.device, source_pts.dtype)                   # (H*W, K+3)
        up_batch = up.unsqueeze(0).expand(B, -1, -1)                                     # (B, H*W, K+3)
        source_coords = torch.bmm(up_batch, W_A)                                          # (B, H*W, 2)
        grid = source_coords.view(B, output_h, output_w, 2)
        return grid


class STN_TPS(nn.Module):
    """TPS Spatial Transformer: localization → grid gen → sample.

    Insert before the CRNN backbone. Trained end-to-end via the downstream
    CTC loss — no separate rectification supervision. Output size matches
    input size (preserves variable-width CTC alignment semantics).
    """

    def __init__(self, num_control_points: int = 20, input_channels: int = 1):
        super().__init__()
        self.locnet = LocalizationNetwork(num_control_points=num_control_points,
                                           input_channels=input_channels)
        self.grid_gen = TPSGridGenerator(num_control_points=num_control_points)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) input images

        Returns:
            rectified: (B, C, H, W) — same shape as input (sampled to rectify)
        """
        B, C, H, W = x.shape
        source_pts = self.locnet(x)                                          # (B, K, 2)
        grid = self.grid_gen(source_pts, H, W)                               # (B, H, W, 2)
        rectified = F.grid_sample(x, grid, mode="bilinear",
                                   padding_mode="border",
                                   align_corners=True)
        return rectified


# --------------------------- smoke test ---------------------------

if __name__ == "__main__":
    import sys, io
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

    stn = STN_TPS(num_control_points=20)
    n_params = sum(p.numel() for p in stn.parameters())
    print(f"STN built. params = {n_params/1e6:.2f}M")

    # Forward dummy input — output matches input dims
    dummy = torch.randn(2, 1, 32, 200)
    out = stn(dummy)
    print(f"Input:  {tuple(dummy.shape)}")
    print(f"Output: {tuple(out.shape)}   expected (2, 1, 32, 200)")

    # Also test a different width — tests the UP_pixels cache
    dummy2 = torch.randn(3, 1, 32, 400)
    out2 = stn(dummy2)
    print(f"Width=400 output: {tuple(out2.shape)}   expected (3, 1, 32, 400)")

    # Check gradients flow (differentiable sampler)
    out.sum().backward()
    for name, p in stn.named_parameters():
        if p.grad is None:
            print(f"  WARN: no gradient for {name}")
    print("Gradients OK — STN is end-to-end differentiable.")
