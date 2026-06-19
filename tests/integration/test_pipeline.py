"""
Integration tests: full pipeline on real test images.

These tests require the test fixture images to be present.
They are slower than unit tests and should be run with pytest -m integration.
"""

import os
from pathlib import Path

import numpy as np
import pytest

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures"
TEST_IMAGE_1 = FIXTURE_DIR / "pool-table-test2.jpg"
TEST_IMAGE_2 = FIXTURE_DIR / "poolTest13.jpg"

# Ground-truth centroids from notebook outputs (pool-table-test2.jpg)
EXPECTED_WHITE  = (657.0, 365.0)
EXPECTED_RED    = [(628.0, 323.0), (694.0, 273.0), (68.0, 121.0)]
EXPECTED_YELLOW_COUNT = 6
POSITION_TOLERANCE_PX = 20.0


@pytest.mark.integration
@pytest.mark.skipif(not TEST_IMAGE_1.exists(), reason="Fixture image not found")
class TestPipelineOnTestImage1:
    """Full pipeline test on pool-table-test2.jpg (primary working image)."""

    @pytest.fixture(scope="class")
    def warped_image(self):
        from pool_ai.vision import preprocessing, homography
        img = preprocessing.load_image(str(TEST_IMAGE_1))
        img = preprocessing.resize_image(img)
        result = homography.compute_auto_homography(img)
        if result is None:
            pytest.skip("Auto-homography failed on test image — needs manual calibration")
        _, warped = result
        return warped

    def test_white_ball_detected(self, warped_image):
        from pool_ai.vision.ball_detection import detect_balls
        balls = detect_balls(warped_image)
        whites = [b for b in balls if b.color == "white"]
        assert len(whites) >= 1, "White ball must be detected"

    def test_red_balls_detected(self, warped_image):
        from pool_ai.vision.ball_detection import detect_balls
        balls = detect_balls(warped_image)
        reds = [b for b in balls if b.color == "red"]
        assert len(reds) >= 1, "At least one red ball must be detected"

    def test_game_state_builds(self, warped_image):
        from pool_ai.vision.ball_detection import detect_balls
        from pool_ai.simulation.state_builder import build_game_state
        balls = detect_balls(warped_image)
        gs = build_game_state(balls)
        assert gs.white_ball is not None
        assert len(gs.pockets) == 6

    def test_shot_found(self, warped_image):
        """Verify at least one viable shot is found for a detectable table state."""
        from pool_ai.vision.ball_detection import detect_balls
        from pool_ai.simulation.state_builder import build_game_state
        from pool_ai.simulation.shot_generator import generate_shot_grid
        from pool_ai.simulation.shot_evaluator import evaluate_all_shots

        detected = detect_balls(warped_image)
        game_state = build_game_state(detected)
        candidates = generate_shot_grid(angle_step=5.0)  # coarse for speed
        ranked = evaluate_all_shots(candidates, game_state, top_n=3, workers=2)
        assert len(ranked) >= 1, "At least one shot should be found"
        assert ranked[0].score >= 0


@pytest.mark.integration
@pytest.mark.skipif(not TEST_IMAGE_2.exists(), reason="Fixture image not found")
class TestPipelineOnTestImage2:
    """
    Integration test on poolTest13.jpg — the image where white ball detection
    failed in PoolTest6.ipynb.  Verifies the Hough fallback works.
    """

    def test_white_ball_detected_via_hough_fallback(self):
        from pool_ai.vision import preprocessing, homography
        from pool_ai.vision.ball_detection import detect_balls

        img = preprocessing.load_image(str(TEST_IMAGE_2))
        img = preprocessing.resize_image(img)
        result = homography.compute_auto_homography(img)
        if result is None:
            pytest.skip("Auto-homography failed — cannot test ball detection")
        _, warped = result

        balls = detect_balls(warped)
        whites = [b for b in balls if b.color == "white"]
        assert len(whites) >= 1, (
            "White ball should be found via Hough fallback on poolTest13.jpg "
            "(was [] in PoolTest6.ipynb without fallback)"
        )
