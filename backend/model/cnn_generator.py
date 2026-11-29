"""CNN Generator decoder for the composite damage prediction pipeline."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class CNNGenerator(nn.Module):
    """Map a Transformer latent tensor to a normalized 2-channel grid."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        latent_channels: int = 128,
        start_height: int = 7,
        start_width: int = 7,
        output_channels: int = 2,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if latent_channels <= 0:
            raise ValueError("latent_channels must be positive")
        if start_height <= 0 or start_width <= 0:
            raise ValueError("decoder start dimensions must be positive")
        if output_channels != 2:
            raise ValueError("CNN Generator must output dB and mV channels")

        self.d_model = d_model
        self.start_height = start_height
        self.start_width = start_width
        self.output_channels = output_channels
        self.latent_projector = nn.Sequential(
            nn.Linear(d_model, latent_channels * start_height * start_width),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, output_channels, kernel_size=3, padding=1),
        )

    def forward(
        self,
        latent: Tensor,
        target_shape: tuple[int, int],
    ) -> Tensor:
        if latent.ndim != 2 or latent.shape[-1] != self.d_model:
            raise ValueError(
                f"latent must have shape [batch, {self.d_model}]"
            )
        if len(target_shape) != 2 or target_shape[0] <= 0 or target_shape[1] <= 0:
            raise ValueError("target_shape must contain positive height and width")

        batch_size = latent.shape[0]
        projected = self.latent_projector(latent)
        spatial = projected.reshape(
            batch_size,
            -1,
            self.start_height,
            self.start_width,
        )
        decoded = self.decoder(spatial)
        output = nn.functional.interpolate(
            decoded,
            size=target_shape,
            mode="bilinear",
            align_corners=False,
        )
        if not torch.isfinite(output).all():
            raise ValueError("CNN Generator produced NaN or infinite values")
        return output
