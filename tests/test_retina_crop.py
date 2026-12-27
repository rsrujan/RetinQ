import unittest
import numpy as np
from src.data.retina_crop import crop_rgb, decide_crop, disagreement


class TestRetinaCrop(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((100, 120, 3), dtype=np.uint8)

    def test_black_frame(self):
        self.assertEqual(decide_crop(self.frame).reason, "review_no_contour")

    def test_dim_field_without_second_contour(self):
        self.frame[:] = 8
        self.assertEqual(decide_crop(self.frame).reason, "review_no_contour")

    def test_stable_crop_keeps_rgb(self):
        self.frame[10:90, 10:110] = [200, 100, 50]
        out, info = crop_rgb(self.frame, margin=5)
        self.assertEqual(info.bounds, (5, 5, 115, 95))
        self.assertEqual(info.reason, "crop_t5")
        np.testing.assert_array_equal(out, self.frame[5:95, 5:115])
        self.assertFalse(np.shares_memory(out, self.frame))

    def test_dim_side_triggers_review(self):
        self.frame[:] = 100
        self.frame[:, :25] = 8
        out, info = crop_rgb(self.frame)
        self.assertEqual(info.reason, "review_disagreement")
        np.testing.assert_array_equal(out, self.frame)

    def test_tiny_bright_region(self):
        self.frame[40:60, 50:70] = 200
        self.assertEqual(decide_crop(self.frame).reason, "review_large_crop")

    def test_clamp_at_edges(self):
        self.frame[1:99, 1:119] = 100
        self.assertEqual(decide_crop(self.frame).bounds, (0, 0, 120, 100))

    def test_same_area_shifted(self):
        self.assertEqual(disagreement((0, 0, 8, 10), (2, 0, 10, 10), 100), 40)

    def test_bad_inputs(self):
        for arr in (self.frame[:, :, 0], self.frame.astype(float), self.frame[:0]):
            with self.assertRaises(ValueError):
                decide_crop(arr)
        with self.assertRaises(ValueError):
            decide_crop(self.frame, -1)
