import unittest

import torch

from backend.model.cnn_generator import CNNGenerator


class Phase5CNNGeneratorTests(unittest.TestCase):
    def test_generator_maps_latent_to_native_grid_shapes(self) -> None:
        generator = CNNGenerator(d_model=128)
        latent = torch.randn(2, 128)
        for height, width in ((100, 55), (105, 55), (200, 129)):
            with self.subTest(shape=(height, width)):
                output = generator(latent, (height, width))
                self.assertEqual(tuple(output.shape), (2, 2, height, width))
                self.assertTrue(torch.isfinite(output).all())

    def test_generator_rejects_wrong_latent_width(self) -> None:
        generator = CNNGenerator(d_model=128)
        with self.assertRaisesRegex(ValueError, "latent must have shape"):
            generator(torch.randn(2, 64), (100, 55))

    def test_generator_rejects_invalid_target_shape(self) -> None:
        generator = CNNGenerator(d_model=128)
        with self.assertRaisesRegex(ValueError, "target_shape"):
            generator(torch.randn(2, 128), (0, 55))

    def test_generator_rejects_non_two_channel_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "dB and mV"):
            CNNGenerator(d_model=128, output_channels=1)


if __name__ == "__main__":
    unittest.main()
