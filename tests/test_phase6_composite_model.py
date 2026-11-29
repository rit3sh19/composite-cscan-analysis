import unittest

import torch
from torch import nn

from backend.model.composite_model import CompositeDamageModel


class Phase6CompositeModelTests(unittest.TestCase):
    def make_model(self) -> CompositeDamageModel:
        return CompositeDamageModel(
            d_model=128,
            layers=2,
            heads=4,
            dropout=0.0,
            pretrained_resnet=False,
            patch_tokenizer=nn.Identity(),
            output_mean=torch.tensor([-50.0, 10.0]),
            output_std=torch.tensor([5.0, 2.0]),
        )

    def test_complete_pipeline_shape_and_latent(self) -> None:
        model = self.make_model()
        images = torch.randn(2, 3, 224, 224)
        features = torch.randn(2, 49, 512)
        parameters = torch.tensor([
            [3.0, 0.5, 8.0, 0.25],
            [4.0, 0.7, 12.0, 0.50],
        ])
        material_ids = torch.tensor([1, 2])
        result = model(
            images,
            parameters,
            material_ids,
            (100, 55),
            feature_tokens=features,
            grid_shape=(7, 7),
        )
        self.assertEqual(tuple(result["latent"].shape), (2, 128))
        self.assertEqual(tuple(result["encoded"].shape), (2, 50, 128))
        self.assertEqual(tuple(result["normalized_output"].shape), (2, 2, 100, 55))
        physical = model.inverse_normalize(result["normalized_output"])
        self.assertEqual(tuple(physical.shape), (2, 2, 100, 55))
        self.assertTrue(torch.isfinite(physical).all())

    def test_pipeline_reports_real_model_stages(self) -> None:
        class FixedFeatureTokenizer(nn.Module):
            def forward(self, surface_images: torch.Tensor) -> torch.Tensor:
                return torch.zeros(
                    surface_images.shape[0],
                    49,
                    512,
                    device=surface_images.device,
                )

        model = CompositeDamageModel(
            d_model=128,
            layers=2,
            heads=4,
            dropout=0.0,
            pretrained_resnet=False,
            patch_tokenizer=FixedFeatureTokenizer(),
        )
        events: list[tuple[str, str]] = []
        model(
            torch.randn(1, 3, 224, 224),
            torch.zeros(1, 4),
            torch.zeros(1, dtype=torch.long),
            (100, 55),
            progress_callback=lambda step, status: events.append((step, status)),
        )

        self.assertEqual(
            events,
            [
                ("feature_extraction", "active"),
                ("feature_extraction", "complete"),
                ("transformer_encoding", "active"),
                ("transformer_encoding", "complete"),
                ("latent_representation", "active"),
                ("latent_representation", "complete"),
                ("cnn_generation", "active"),
                ("cnn_generation", "complete"),
            ],
        )

    def test_normalization_statistics_are_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "output_std"):
            CompositeDamageModel(
                d_model=128,
                pretrained_resnet=False,
                patch_tokenizer=nn.Identity(),
                output_mean=torch.tensor([0.0, 0.0]),
                output_std=torch.tensor([1.0, 0.0]),
            )

    def test_surface_input_shape_is_validated(self) -> None:
        model = self.make_model()
        with self.assertRaisesRegex(ValueError, "surface_images"):
            model(
                torch.randn(2, 1, 224, 224),
                torch.randn(2, 4),
                torch.tensor([1, 2]),
                (100, 55),
                feature_tokens=torch.randn(2, 49, 512),
            )


if __name__ == "__main__":
    unittest.main()
