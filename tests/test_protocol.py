"""Small CPU-only checks. No MVTec images, network or checkpoints required."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from partsubad.budget import sample_plan
from partsubad.grouping import align, indices, lift, links
from partsubad.metrics import heatmap, outside_margin
from partsubad.model import descriptors
from partsubad.protocol import CATEGORIES, TRAIN_COUNTS, angles, supports


class ProtocolTests(unittest.TestCase):
    def test_selection_is_nested(self):
        def listing(folder, pattern):
            n = TRAIN_COUNTS[folder.parent.parent.name]
            return [folder / f"{i:03}.png" for i in range(n)]

        with patch.object(Path, "glob", listing):
            root = Path("virtual")
            picks = supports(root, 42)
            self.assertEqual(picks, supports(root, 42))
            self.assertNotEqual(picks, supports(root, 43))
            self.assertTrue(all(len(set(v)) == 4 for v in picks.values()))
            self.assertEqual(picks["screw"][0].name, "282.png")
            for c in CATEGORIES:
                self.assertEqual(supports(root, 42, [c])[c], picks[c])

    def test_angles(self):
        self.assertAlmostEqual(
            angles("bottle", 42, 0)[0, 1],
            float(
                torch.empty(769).uniform_(
                    0, 345, generator=torch.Generator().manual_seed(42)
                )[-1]
            ),
        )
        np.testing.assert_allclose(angles("screw", 42, 0)[0, 1], 174.17108154296875)
        self.assertFalse(np.array_equal(angles("cable", 43, 0), angles("cable", 43, 1)))
        self.assertEqual(angles("transistor", 42, 2).shape, (2, 1))

    def test_rotation_preserves_special_groups(self):
        g = np.zeros((1, 32, 32), np.int32)
        g[0, 0, 0] = -1
        g[0, 12:20, 12:20] = 1
        idx = indices([np.array([[0, 45], [0, 20]])])
        a, b = lift(g, idx)
        np.testing.assert_array_equal(a[:1024], g.ravel())
        self.assertEqual(set(np.unique(b)), {-2, -1, 0, 1})

    def test_match(self):
        self.assertEqual(links(np.array([[0.95, 0.94]])), [])
        self.assertEqual(links(np.array([[0.79]])), [])
        self.assertEqual(
            links(np.array([[0.92, 0.21], [0.21, 0.9]])), [(0.92, 0, 0), (0.9, 1, 1)]
        )
        left = np.array([[1, 1], [2, -1]])
        right = np.array([[4, 4], [5, 0]])
        x = np.array([[1, 0], [1, 0], [0, 1], [0, 0]], np.float32)
        g, rows = align([x, x], [left, right])
        np.testing.assert_array_equal(g[0, 0], g[1, 0])
        self.assertEqual(len(rows), 4)
        self.assertEqual(g[0, -1, -1], -1)
        self.assertEqual(g[1, -1, -1], 0)

    def test_no_transitive_group(self):
        # Angles 0, 30, 60 degrees. Adjacent pairs pass but the endpoints fail.
        phis = np.deg2rad([0, 30, 60])
        xs = [np.array([[np.cos(a), np.sin(a)]]) for a in phis]
        g, _ = align(xs, [np.ones((1, 1), int)] * 3)
        self.assertEqual(len(np.unique(g)), 2)

    def test_budget_and_padding(self):
        g = np.zeros((2, 1024), int)
        g[0, :10] = 1
        g[1, :18] = 1
        g[:, 40:48] = -1
        a = sample_plan("cable", 43, 2, g, 1)
        self.assertEqual((a == 1).sum(), 14)
        np.testing.assert_array_equal(g[g <= 0], a[g <= 0])
        np.testing.assert_array_equal(a, sample_plan("cable", 43, 2, g, 1))

    def test_margin_applied_after_smoothing(self):
        bg = np.ones((512, 512), bool)
        bg[100, 100] = False
        gate = outside_margin(bg, 64)
        self.assertFalse(gate[100, 164])
        self.assertTrue(gate[100, 165])
        result = heatmap(np.ones((32, 32)), gate)
        self.assertEqual(result[100, 165], 0.0)
        self.assertEqual(result[100, 164], 1.0)

    def test_context_stays_in_one_view(self):
        x = torch.zeros(2048, 768)
        x[:1024, 0] = 1
        x[1024:, 1] = 1
        z = descriptors(x)
        self.assertTrue(torch.equal(z[:, :768], z[:, 768:]))


if __name__ == "__main__":
    unittest.main()
