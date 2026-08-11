import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import torch

# Ensure repository root is on path when running from tests/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from consistory_cache import create_latents


def _make_generator(device=None):
    """Factory that simulates a CPU-only environment by refusing CUDA."""
    if device is not None and "cuda" in str(device):
        raise RuntimeError("CUDA not available")
    return _real_generator(device)


_real_generator = torch.Generator


class TestCreateLatents(unittest.TestCase):
    def _mock_pipeline(self):
        story_pipeline = MagicMock()
        story_pipeline.unet.config.in_channels = 4
        return story_pipeline

    def test_int_seed_cpu_device(self):
        """create_latents must not hardcode a CUDA generator when device is CPU."""
        story_pipeline = self._mock_pipeline()

        with patch("consistory_cache.torch.Generator", side_effect=_make_generator):
            latents, generator = create_latents(
                story_pipeline,
                seed=42,
                batch_size=2,
                same_latent=False,
                device=torch.device("cpu"),
                float_type=torch.float32,
            )

        self.assertEqual(latents.shape, (2, 4, 128, 128))
        self.assertEqual(latents.device, torch.device("cpu"))
        self.assertIsInstance(generator, torch.Generator)

    def test_list_seed_cpu_device(self):
        story_pipeline = self._mock_pipeline()

        with patch("consistory_cache.torch.Generator", side_effect=_make_generator):
            latents, generator = create_latents(
                story_pipeline,
                seed=[1, 2],
                batch_size=2,
                same_latent=False,
                device=torch.device("cpu"),
                float_type=torch.float32,
            )

        self.assertEqual(latents.shape, (2, 4, 128, 128))
        self.assertEqual(latents.device, torch.device("cpu"))
        self.assertIsInstance(generator, torch.Generator)

