"""Synthetic checks. Run with python -m unittest test_surge_segment."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import surge_segment as surge


class SegmentationTest(unittest.TestCase):
    def test_equal_patient_weight(self):
        short = [(1., 1.)]
        long = [(3., 9.)] * 10
        stats = surge._average(surge._average(case) for case in (short, long))
        self.assertEqual(stats, (2., 5.))

    def test_image_vote(self):
        score = torch.tensor([2., 1., -1., -2.])
        features = torch.eye(2).repeat(2, 1)
        visible = torch.tensor([1., 0., 0., 1.])
        result = surge._refine(score, features, visible)
        torch.testing.assert_close(result, torch.tensor([1.5, 0., 0., -1.5]))
        for x, y in [(score.abs(), features), (score, torch.ones_like(features))]:
            torch.testing.assert_close(surge._refine(x, y, visible), x)

    @patch.object(surge, "GRID", (2, 3))
    @patch.object(surge, "POSITIONAL_DIMS", 1)
    def test_fit_and_predict(self):
        # The first channel encodes position. The last two distinguish tissue.
        position = torch.arange(6.)
        blank = torch.stack([position, position * 0, position * 0], dim=1)
        tokens = torch.tensor([[0., 1., .1], [0., .8, .2], [0., .1, 1.],
                               [0., .9, .2], [0., .2, .8], [0., .1, 1.]])
        labels = np.array([[255, 255, 0], [255, 0, 0]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            image, mask = Path(tmp) / "a.jpg", Path(tmp) / "a.png"
            Image.new("RGB", (3, 2), "white").save(image)
            Image.fromarray(labels).save(mask)
            layers = [(blank, None), (tokens, None), (tokens, tokens)]
            with patch.object(surge, "_features", side_effect=layers):
                head = surge.fit(None, [[(image, mask)]])
                result = surge.predict(None, head, image)
            np.testing.assert_array_equal(result, labels > 0)
