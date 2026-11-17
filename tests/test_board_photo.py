import unittest

import cv2
import numpy as np
from PIL import Image
from unittest.mock import patch

from bot.services.board_photo import rectify_board_photo


class BoardPhotoTests(unittest.TestCase):
    def test_camera_perspective_is_warped_to_a_square_board(self):
        square = 90
        board = np.zeros((square * 8, square * 8, 3), dtype=np.uint8)
        light = np.array((235, 237, 208), dtype=np.uint8)
        dark = np.array((119, 149, 86), dtype=np.uint8)
        for row in range(8):
            for col in range(8):
                color = light if (row + col) % 2 == 0 else dark
                board[row * square : (row + 1) * square, col * square : (col + 1) * square] = color

        source = np.full((1200, 1400, 3), 42, dtype=np.uint8)
        source[100:820, 200:920] = board
        source_corners = np.float32([[200, 100], [920, 100], [920, 820], [200, 820]])
        photo_corners = np.float32([[260, 160], [1120, 230], [1040, 1080], [180, 980]])
        transform = cv2.getPerspectiveTransform(source_corners, photo_corners)
        photo = cv2.warpPerspective(source, transform, (1400, 1200))

        rectified = rectify_board_photo(Image.fromarray(photo))

        self.assertIsNotNone(rectified)
        assert rectified is not None
        self.assertEqual(rectified.size, (1024, 1024))
        pixels = np.asarray(rectified)
        centers = [pixels[(rank * 8 + 4) * 16, (file * 8 + 4) * 16] for rank in range(8) for file in range(8)]
        self.assertGreater(np.linalg.norm(centers[0].astype(float) - centers[1].astype(float)), 80)

    def test_grid_lines_can_rectify_a_populated_camera_photo(self):
        square = 90
        board = np.zeros((square * 8, square * 8, 3), dtype=np.uint8)
        light = np.array((235, 237, 208), dtype=np.uint8)
        dark = np.array((119, 149, 86), dtype=np.uint8)
        for row in range(8):
            for col in range(8):
                color = light if (row + col) % 2 == 0 else dark
                board[row * square : (row + 1) * square, col * square : (col + 1) * square] = color

        # Simple piece silhouettes interrupt square interiors without covering
        # the checker grid, as they do in a camera photo of a screen.
        for row, col, color in (
            (0, 0, (20, 20, 20)), (1, 4, (20, 20, 20)), (3, 3, (20, 20, 20)),
            (4, 1, (20, 20, 20)), (6, 4, (245, 245, 245)), (7, 6, (245, 245, 245)),
        ):
            center = (col * square + square // 2, row * square + square // 2)
            cv2.circle(board, center, 26, color, thickness=-1)
            cv2.ellipse(board, center, (31, 14), 0, 0, 360, color, thickness=-1)

        source = np.full((1200, 1400, 3), 42, dtype=np.uint8)
        source[100:820, 200:920] = board
        source_corners = np.float32([[200, 100], [920, 100], [920, 820], [200, 820]])
        photo_corners = np.float32([[260, 160], [1120, 230], [1040, 1080], [180, 980]])
        transform = cv2.getPerspectiveTransform(source_corners, photo_corners)
        photo = cv2.warpPerspective(source, transform, (1400, 1200))

        # Force the Hough grid fallback: piece shapes can make a classic
        # checkerboard-corner search return no result on real positions.
        with patch("bot.services.board_photo.cv2.findChessboardCornersSB", return_value=(False, None)):
            rectified = rectify_board_photo(Image.fromarray(photo))

        self.assertIsNotNone(rectified)
        assert rectified is not None
        self.assertEqual(rectified.size, (1024, 1024))
        pixels = np.asarray(rectified.convert("L"))
        row_contrasts = []
        for row in range(8):
            means = []
            for col in range(8):
                x = round((col + 0.18) * 128)
                y = round((row + 0.18) * 128)
                means.append(float(np.mean(pixels[y - 3 : y + 4, x - 3 : x + 4])))
            row_contrasts.append(float(np.median(np.abs(np.diff(means)))))
        self.assertGreater(min(row_contrasts), 25)

    def test_non_board_image_is_left_for_the_existing_recognizer(self):
        image = Image.new("RGB", (640, 480), "#303030")

        self.assertIsNone(rectify_board_photo(image))


if __name__ == "__main__":
    unittest.main()
