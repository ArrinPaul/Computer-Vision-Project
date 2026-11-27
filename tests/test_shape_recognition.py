import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from modes.shape_recognition import detect_shape


def blank():
    return np.zeros((400, 400, 3), dtype=np.uint8)


class ShapeTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(detect_shape(blank())[0], "empty")
        self.assertEqual(detect_shape(None)[0], "empty")

    def test_tiny_mark_is_not_classified(self):
        img = blank()
        cv2.circle(img, (200, 200), 5, (0, 0, 255), 2)
        self.assertEqual(detect_shape(img)[0], "small_shape")

    def test_circle(self):
        img = blank()
        cv2.circle(img, (200, 200), 100, (0, 255, 0), 4)
        self.assertEqual(detect_shape(img)[0], "circle")

    def test_nearly_closed_circle_is_still_a_circle(self):
        img = blank()
        cv2.ellipse(img, (200, 200), (100, 100), 0, 2, 358, (0, 0, 255), 4)  # ~7px gap, as in a hand-drawn loop
        self.assertEqual(detect_shape(img)[0], "circle")

    def test_triangle(self):
        img = blank()
        cv2.polylines(img, [np.array([[200, 80], [80, 320], [320, 320]])], True, (255, 255, 255), 4)
        self.assertEqual(detect_shape(img)[0], "triangle")

    def test_square_and_rectangle(self):
        img = blank()
        cv2.rectangle(img, (100, 100), (300, 300), (255, 0, 0), 4)
        self.assertEqual(detect_shape(img)[0], "square")
        img = blank()
        cv2.rectangle(img, (50, 120), (350, 280), (255, 0, 0), 4)
        self.assertEqual(detect_shape(img)[0], "rectangle")

    def test_picks_the_largest_shape(self):
        img = blank()
        cv2.circle(img, (100, 100), 30, (0, 255, 0), 3)
        cv2.rectangle(img, (180, 180), (380, 380), (0, 255, 0), 4)
        self.assertEqual(detect_shape(img)[0], "square")


if __name__ == "__main__":
    unittest.main()
