import unittest

import torch

from backend.model.transformer_encoder import (
    ParameterTokenEncoder,
    ResNet18PatchTokenizer,
    Sinusoidal2DPositionalEncoding,
    TransformerEncoder,
)


class Phase4TransformerEncoderTests(unittest.TestCase):
    def test_resnet_patch_tokenizer_can_be_built_for_checkpoint_loading(self) -> None:
        tokenizer = ResNet18PatchTokenizer(pretrained=False)
        self.assertEqual(tokenizer.layer4[-1].conv2.out_channels, 512)

    def test_positional_encoding_preserves_patch_count(self) -> None:
        encoding = Sinusoidal2DPositionalEncoding(128)
        tokens = torch.randn(2, 49, 128)
        result = encoding(tokens, (7, 7))
        self.assertEqual(tuple(result.shape), (2, 49, 128))
        self.assertTrue(torch.isfinite(result).all())

    def test_parameter_tokens_are_appended_to_patch_tokens(self) -> None:
        encoder = TransformerEncoder(d_model=128, layers=2, heads=4, dropout=0.0)
        feature_tokens = torch.randn(2, 49, 512)
        parameters = torch.tensor([
            [3.0, 0.5, 8.0, 0.25],
            [4.0, 0.7, 12.0, 0.50],
        ])
        material_ids = torch.tensor([1, 2])
        latent, encoded = encoder.encode_feature_tokens(
            feature_tokens,
            (7, 7),
            parameters,
            material_ids,
        )
        self.assertEqual(tuple(latent.shape), (2, 128))
        self.assertEqual(tuple(encoded.shape), (2, 50, 128))
        self.assertTrue(torch.isfinite(latent).all())

    def test_parameter_encoder_validates_shapes(self) -> None:
        encoder = ParameterTokenEncoder(128)
        with self.assertRaisesRegex(ValueError, "parameters must have shape"):
            encoder(torch.randn(2, 3), torch.tensor([1, 2]))


if __name__ == "__main__":
    unittest.main()
