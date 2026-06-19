"""Unit tests for vision pipeline modules."""

import numpy as np
import pytest

from pool_ai import config


class TestPreprocessing:
    def test_load_nonexistent_raises(self):
        from pool_ai.vision.preprocessing import load_image
        with pytest.raises(FileNotFoundError):
            load_image("/nonexistent/path.jpg")

    def test_resize_downscales(self):
        from pool_ai.vision.preprocessing import resize_image
        large = np.zeros((2000, 3000, 3), dtype=np.uint8)
        resized = resize_image(large, max_dim=1200)
        assert max(resized.shape[:2]) <= 1200

    def test_resize_no_upscale(self):
        from pool_ai.vision.preprocessing import resize_image
        small = np.zeros((300, 400, 3), dtype=np.uint8)
        result = resize_image(small, max_dim=1200)
        assert result.shape == small.shape

    def test_apply_sharpening_returns_same_shape(self):
        from pool_ai.vision.preprocessing import apply_sharpening
        img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        sharpened = apply_sharpening(img)
        assert sharpened.shape == img.shape


class TestTableDetection:
    def _green_image(self, h=300, w=400):
        """Create a BGR image that is all green felt."""
        import cv2
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Mid-range green in HSV: H≈60, S≈200, V≈180
        hsv = np.full((h, w, 3), [60, 200, 180], dtype=np.uint8)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return img

    def test_detect_table_contour_finds_green(self):
        from pool_ai.vision.table_detection import detect_table_contour
        import cv2
        img = self._green_image()
        contour = detect_table_contour(img)
        assert contour is not None, "Should detect all-green image as table"

    def test_detect_table_contour_rejects_blue(self):
        from pool_ai.vision.table_detection import detect_table_contour
        import cv2
        # Pure blue image (no green)
        img = np.full((300, 400, 3), [255, 0, 0], dtype=np.uint8)  # BGR blue
        contour = detect_table_contour(img)
        assert contour is None, "Blue image should not be detected as table"

    def test_order_quad_points_tl_first(self):
        from pool_ai.vision.table_detection import order_quad_points
        pts = np.array([[100, 0], [0, 0], [100, 100], [0, 100]], dtype=np.float32)
        ordered = order_quad_points(pts)
        # TL = min x+y = (0,0)
        assert ordered[0][0] == 0 and ordered[0][1] == 0


class TestBallDetection:
    def _make_hsv_image_with_ball(self, ball_hsv, center, radius=20, size=(200, 300)):
        """Create a BGR image with a single ball of the given HSV colour."""
        import cv2
        h, w = size
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Draw ball as filled circle in HSV space
        hsv_img = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.circle(hsv_img, center, radius, ball_hsv, -1)
        bgr = cv2.cvtColor(hsv_img, cv2.COLOR_HSV2BGR)
        return bgr

    def test_detect_red_ball(self):
        from pool_ai.vision.ball_detection import detect_balls
        # Red in HSV: H=5, S=200, V=200
        img = self._make_hsv_image_with_ball((5, 200, 200), (150, 100))
        balls = detect_balls(img)
        red_balls = [b for b in balls if b.color == "red"]
        assert len(red_balls) >= 1, "Should detect at least one red ball"
        cx, cy = red_balls[0].center
        assert abs(cx - 150) < 15
        assert abs(cy - 100) < 15

    def test_detect_yellow_ball(self):
        from pool_ai.vision.ball_detection import detect_balls
        # Yellow in HSV: H=25, S=200, V=220
        img = self._make_hsv_image_with_ball((25, 200, 220), (100, 80))
        balls = detect_balls(img)
        yellow_balls = [b for b in balls if b.color == "yellow"]
        assert len(yellow_balls) >= 1

    def test_confidence_in_range(self):
        from pool_ai.vision.ball_detection import _compute_confidence
        conf = _compute_confidence(config.EXPECTED_BALL_AREA)
        assert abs(conf - 1.0) < 1e-6, "Exact expected area should give confidence=1.0"

        conf_small = _compute_confidence(config.EXPECTED_BALL_AREA * 0.1)
        assert 0.0 <= conf_small <= 1.0


class TestStateBuilder:
    def test_build_game_state_assigns_white_first(self):
        from pool_ai.vision.ball_detection import DetectedBall
        from pool_ai.simulation.state_builder import build_game_state

        detected = [
            DetectedBall(center=(100.0, 100.0), color="red",    area=1200.0, confidence=0.9),
            DetectedBall(center=(200.0, 200.0), color="white",  area=1200.0, confidence=0.9),
            DetectedBall(center=(300.0, 300.0), color="yellow", area=1200.0, confidence=0.9),
        ]
        gs = build_game_state(detected)
        assert gs.white_ball.color == "white"
        assert gs.white_ball.id == 0
        assert gs.white_ball_id == 0

    def test_build_game_state_no_white_raises(self):
        from pool_ai.vision.ball_detection import DetectedBall
        from pool_ai.simulation.state_builder import build_game_state

        detected = [
            DetectedBall(center=(100.0, 100.0), color="red", area=1200.0, confidence=0.9),
        ]
        with pytest.raises(ValueError, match="white"):
            build_game_state(detected)

    def test_deep_copy_is_independent(self):
        from pool_ai.vision.ball_detection import DetectedBall
        from pool_ai.simulation.state_builder import build_game_state

        detected = [
            DetectedBall(center=(200.0, 200.0), color="white", area=1200.0, confidence=0.9),
            DetectedBall(center=(400.0, 300.0), color="red",   area=1200.0, confidence=0.9),
        ]
        gs = build_game_state(detected)
        copy = gs.deep_copy()

        # Mutate copy — original must not change
        copy.white_ball.position[0] = 9999.0
        assert gs.white_ball.position[0] != 9999.0
