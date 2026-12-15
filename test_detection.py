"""Offline checks for the published model and alert logic."""
import unittest
from pathlib import Path

import numpy as np
import torch

from model import load_checkpoint
from realtime_detect import closed_count, crop_eye, resolve_default_model_path


class DetectionTests(unittest.TestCase):
    def test_checkpoint(self):
        model, meta = load_checkpoint(resolve_default_model_path(Path(__file__).parent))
        self.assertEqual(meta["class_to_idx"], {"open": 0, "closed": 1})
        size = meta["input_size"]
        with torch.inference_mode():
            logits = model(torch.zeros(1, 3, size, size))
        self.assertEqual(tuple(logits.shape), (1, 2))
        self.assertTrue(torch.isfinite(logits).all())

    def test_counter(self):
        count = 0
        for i in range(5):
            count = closed_count(count, .7, .9, .4)
            self.assertEqual(count, i + 1)
        self.assertEqual(closed_count(count, .4, .9, .4), 0)
        self.assertEqual(closed_count(count, .9, .2, .4), 0)

    def test_crop_near_edge(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[0, 0] = 255
        crop = crop_eye(frame, np.array([[1, 1], [10, 4]]))
        self.assertEqual(int(crop[0, 0, 0]), 255)
        self.assertLess(crop.shape[1], 30)


if __name__ == "__main__":
    unittest.main()
