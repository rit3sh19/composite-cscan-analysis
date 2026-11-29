"""Integrated Input -> ResNet tokens -> Transformer -> latent -> CNN pipeline."""

from __future__ import annotations

from typing import Any

from typing import Callable

import torch
from torch import Tensor, nn

from .cnn_generator import CNNGenerator
from .transformer_encoder import ResNet18PatchTokenizer, TransformerEncoder


class CompositeDamageModel(nn.Module):
    """Wire the complete mandatory architecture in one reviewable module."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        layers: int = 3,
        heads: int = 4,
        dropout: float = 0.1,
        material_vocab_size: int = 32,
        pretrained_resnet: bool = True,
        patch_tokenizer: nn.Module | None = None,
        transformer_encoder: TransformerEncoder | None = None,
        cnn_generator: CNNGenerator | None = None,
        output_mean: Tensor | None = None,
        output_std: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.patch_tokenizer = (
            patch_tokenizer
            if patch_tokenizer is not None
            else ResNet18PatchTokenizer(pretrained=pretrained_resnet)
        )
        self.transformer_encoder = transformer_encoder or TransformerEncoder(
            d_model=d_model,
            layers=layers,
            heads=heads,
            dropout=dropout,
            material_vocab_size=material_vocab_size,
            resnet_pretrained=pretrained_resnet,
        )
        self.cnn_generator = cnn_generator or CNNGenerator(d_model=d_model)

        if output_mean is None:
            output_mean = torch.zeros(2)
        if output_std is None:
            output_std = torch.ones(2)
        if output_mean.shape != (2,) or output_std.shape != (2,):
            raise ValueError("output_mean and output_std must have shape [2]")
        if not torch.isfinite(output_mean).all() or not torch.isfinite(output_std).all():
            raise ValueError("normalization statistics must be finite")
        if (output_std <= 0).any():
            raise ValueError("output_std values must be positive")
        self.register_buffer("output_mean", output_mean.reshape(2, 1, 1))
        self.register_buffer("output_std", output_std.reshape(2, 1, 1))

    def forward(
        self,
        surface_images: Tensor,
        parameters: Tensor,
        material_ids: Tensor,
        target_shape: tuple[int, int],
        *,
        feature_tokens: Tensor | None = None,
        grid_shape: tuple[int, int] | None = None,
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> dict[str, Tensor]:
        if surface_images.ndim != 4 or surface_images.shape[1] != 3:
            raise ValueError("surface_images must have shape [batch, 3, height, width]")

        if feature_tokens is None:
            if progress_callback is not None:
                progress_callback("feature_extraction", "active")
            feature_tokens = self.patch_tokenizer(surface_images)
            if progress_callback is not None:
                progress_callback("feature_extraction", "complete")
        if grid_shape is None:
            grid_shape = (
                max(1, surface_images.shape[-2] // 32),
                max(1, surface_images.shape[-1] // 32),
            )

        latent, encoded = self.transformer_encoder.encode_feature_tokens(
            feature_tokens,
            grid_shape,
            parameters,
            material_ids,
            progress_callback=progress_callback,
        )
        if progress_callback is not None:
            progress_callback("cnn_generation", "active")
        normalized_output = self.cnn_generator(latent, target_shape)
        if progress_callback is not None:
            progress_callback("cnn_generation", "complete")
        if not torch.isfinite(normalized_output).all():
            raise ValueError("composite model produced NaN or infinite values")
        return {
            "latent": latent,
            "encoded": encoded,
            "normalized_output": normalized_output,
        }

    def inverse_normalize(self, normalized_output: Tensor) -> Tensor:
        if normalized_output.ndim != 4 or normalized_output.shape[1] != 2:
            raise ValueError("normalized_output must have shape [batch, 2, height, width]")
        return normalized_output * self.output_std + self.output_mean
