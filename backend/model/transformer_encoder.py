"""ResNet18 patch tokenization and Transformer encoder for Phase 4."""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor, nn


class PretrainedResNet18UnavailableError(RuntimeError):
    """Raised when the required pretrained ResNet18 runtime is unavailable."""


class ResNet18PatchTokenizer(nn.Module):
    """Truncate pretrained ResNet18 before avgpool/fc and emit spatial patch tokens."""

    def __init__(self, *, pretrained: bool = True) -> None:
        super().__init__()
        try:
            from torchvision import models
            from torchvision.models import ResNet18_Weights
        except ImportError as error:
            raise PretrainedResNet18UnavailableError(
                "torchvision is required to load pretrained ResNet18 weights"
            ) from error

        try:
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            backbone = models.resnet18(weights=weights)
        except Exception as error:
            message = (
                "could not load pretrained ResNet18 weights; inference must not use random weights"
                if pretrained
                else "could not construct the ResNet18 checkpoint architecture"
            )
            raise PretrainedResNet18UnavailableError(message) from error

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, surface_images: Tensor) -> Tensor:
        if surface_images.ndim != 4 or surface_images.shape[1] != 3:
            raise ValueError("surface_images must have shape [batch, 3, height, width]")
        features = self.stem(surface_images)
        features = self.layer1(features)
        features = self.layer2(features)
        features = self.layer3(features)
        features = self.layer4(features)
        return features.flatten(2).transpose(1, 2)


class Sinusoidal2DPositionalEncoding(nn.Module):
    """Generate deterministic row/column 2D positional embeddings."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        if d_model < 4:
            raise ValueError("d_model must be at least 4")
        self.d_model = d_model

    def forward(self, tokens: Tensor, grid_shape: tuple[int, int]) -> Tensor:
        height, width = grid_shape
        if tokens.shape[1] != height * width:
            raise ValueError(
                f"token count {tokens.shape[1]} does not match grid {grid_shape}"
            )
        y_dimension = self.d_model // 2
        x_dimension = self.d_model - y_dimension
        half_y = y_dimension // 2
        half_x = x_dimension // 2
        y = torch.arange(height, dtype=tokens.dtype, device=tokens.device)
        x = torch.arange(width, dtype=tokens.dtype, device=tokens.device)

        y_freq = torch.exp(
            torch.arange(half_y, dtype=tokens.dtype, device=tokens.device)
            * (-math.log(10000.0) / max(half_y - 1, 1))
        )
        x_freq = torch.exp(
            torch.arange(half_x, dtype=tokens.dtype, device=tokens.device)
            * (-math.log(10000.0) / max(half_x - 1, 1))
        )
        y_angles = y[:, None] * y_freq[None, :]
        x_angles = x[:, None] * x_freq[None, :]
        y_embed = torch.cat([torch.sin(y_angles), torch.cos(y_angles)], dim=-1)
        x_embed = torch.cat([torch.sin(x_angles), torch.cos(x_angles)], dim=-1)

        encoding = torch.zeros(
            height,
            width,
            self.d_model,
            dtype=tokens.dtype,
            device=tokens.device,
        )
        y_width = y_embed.shape[-1]
        x_width = x_embed.shape[-1]
        encoding[..., :y_width] = y_embed[:, None, :].expand(-1, width, -1)
        encoding[..., y_width:y_width + x_width] = x_embed[None, :, :].expand(height, -1, -1)
        if y_width + x_width < self.d_model:
            encoding[..., y_width + x_width:] = 0.0
        return tokens + encoding.reshape(1, height * width, self.d_model)


class ParameterTokenEncoder(nn.Module):
    """Encode thickness, layup, ply count, and material as appended tokens."""

    def __init__(self, d_model: int, material_vocab_size: int = 32) -> None:
        super().__init__()
        self.material_embedding = nn.Embedding(material_vocab_size, d_model)
        self.token_projection = nn.Linear(4, d_model)
        self.output_projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        parameters: Tensor,
        material_ids: Tensor,
    ) -> Tensor:
        if parameters.ndim != 2 or parameters.shape[1] != 4:
            raise ValueError("parameters must have shape [batch, 4]")
        if material_ids.ndim != 1 or material_ids.shape[0] != parameters.shape[0]:
            raise ValueError("material_ids must have shape [batch]")
        numeric_tokens = self.token_projection(parameters)
        material_tokens = self.material_embedding(material_ids)
        combined = (numeric_tokens + material_tokens).unsqueeze(1)
        return self.output_projection(combined)


class TransformerEncoder(nn.Module):
    """Encode image patch tokens and parameter tokens into a pooled latent."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        layers: int = 3,
        heads: int = 4,
        dropout: float = 0.1,
        material_vocab_size: int = 32,
        resnet_pretrained: bool = True,
    ) -> None:
        super().__init__()
        if d_model % heads != 0:
            raise ValueError("d_model must be divisible by heads")
        if not 128 <= d_model <= 256:
            raise ValueError("d_model must be within 128-256")
        if not 2 <= layers <= 4:
            raise ValueError("layers must be within 2-4")

        self.d_model = d_model
        self.feature_projector = nn.Linear(512, d_model)
        self.positional_encoding = Sinusoidal2DPositionalEncoding(d_model)
        self.parameter_tokens = ParameterTokenEncoder(d_model, material_vocab_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.output_norm = nn.LayerNorm(d_model)
        self.resnet_pretrained = resnet_pretrained

    def encode_feature_tokens(
        self,
        feature_tokens: Tensor,
        grid_shape: tuple[int, int],
        parameters: Tensor,
        material_ids: Tensor,
        *,
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> tuple[Tensor, Tensor]:
        if feature_tokens.ndim != 3 or feature_tokens.shape[-1] != 512:
            raise ValueError("feature_tokens must have shape [batch, patches, 512]")
        if progress_callback is not None:
            progress_callback("transformer_encoding", "active")
        patch_tokens = self.feature_projector(feature_tokens)
        patch_tokens = self.positional_encoding(patch_tokens, grid_shape)
        parameter_tokens = self.parameter_tokens(parameters, material_ids)
        tokens = torch.cat([patch_tokens, parameter_tokens], dim=1)
        encoded = self.output_norm(self.encoder(tokens))
        if progress_callback is not None:
            progress_callback("transformer_encoding", "complete")
            progress_callback("latent_representation", "active")
        latent = encoded.mean(dim=1)
        if progress_callback is not None:
            progress_callback("latent_representation", "complete")
        return latent, encoded

