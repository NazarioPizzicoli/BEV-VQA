"""
Unit tests for Density Head module and gradient conflict measurement.
"""

from pathlib import Path
import sys
import unittest
import torch
import torch.nn as nn

TEST_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEST_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_density_head_ablation import DensityHead, compute_gradient_cosine_similarity
from bev_vqa.models.projector import ProjectorConfig, build_projector


class TestDensityHead(unittest.TestCase):

    def test_density_head_shape(self):
        """Verifica che la DensityHead accetti (B, 32, 2048) e produca (B, 1)."""
        head = DensityHead(in_features=2048, hidden_dim=512)
        dummy_tokens = torch.randn(4, 32, 2048)
        pred = head(dummy_tokens)
        self.assertEqual(pred.shape, (4, 1))

    def test_gradient_flow_through_projector(self):
        """Verifica che la loss della DensityHead propaghi i gradienti fino ai pesi del proiettore."""
        cfg = ProjectorConfig(
            arch_type="multiscale_peak",
            pos_embed_type="2d_polar_metric",
            num_tokens=32,
            spatial_shape=(8, 4),
            projector_output_size=2048,
        )
        proj = build_projector(cfg)
        head = DensityHead(in_features=2048, hidden_dim=256)

        bev = torch.randn(2, 128, 200, 200)
        tokens = proj(bev)
        pred_count = head(tokens)
        target_count = torch.tensor([[3.0], [5.0]])

        loss = nn.SmoothL1Loss()(pred_count, target_count)
        loss.backward()

        first_param = next(proj.parameters())
        self.assertIsNotNone(first_param.grad)
        self.assertTrue(torch.isfinite(first_param.grad).all())

    def test_gradient_cosine_similarity_measurement(self):
        """Verifica il corretto calcolo del conflitto di gradienti."""
        linear = nn.Linear(10, 10)
        x = torch.randn(5, 10)
        out = linear(x)

        # Due loss arbitrarie
        loss1 = out.sum()
        loss2 = -out.sum()  # Gradienti esattamente opposti -> cos_sim deve essere -1.0

        cos_sim = compute_gradient_cosine_similarity(loss1, loss2, list(linear.parameters()))
        self.assertAlmostEqual(cos_sim, -1.0, places=3)


if __name__ == "__main__":
    unittest.main()
