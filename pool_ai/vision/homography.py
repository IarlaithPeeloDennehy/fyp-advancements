"""Perspective homography: camera view → 800×600 top-down table view."""

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from pool_ai import config
from pool_ai.vision import table_detection, preprocessing

logger = logging.getLogger(__name__)

DST_SIZE = (config.TABLE_WIDTH, config.TABLE_HEIGHT)
DST_CORNERS = np.array(
    [[0, 0], [DST_SIZE[0], 0], [DST_SIZE[0], DST_SIZE[1]], [0, DST_SIZE[1]]],
    dtype=np.float32,
)


class HomographyError(RuntimeError):
    """Raised when homography cannot be computed and no interactive fallback is available."""


def compute_auto_homography(
    image: np.ndarray,
    dst_size: Tuple[int, int] = DST_SIZE,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Attempt fully automatic homography via green-table corner detection.

    Returns (H_matrix, warped_image) on success, None on failure.
    Caller is responsible for falling back to manual selection.
    """
    contour = table_detection.detect_table_contour(image)
    if contour is None:
        logger.warning("Auto-homography: no table contour found")
        return None

    quad = table_detection.get_table_bounding_quad(contour)
    if quad is None:
        logger.warning("Auto-homography: could not extract 4-corner quad")
        return None

    return _compute_homography_from_points(image, quad, dst_size)


def compute_manual_homography(
    image: np.ndarray,
    src_points: np.ndarray,
    dst_size: Tuple[int, int] = DST_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute homography from 4 manually-provided source points.

    src_points: (4, 2) float32 in TL→TR→BR→BL order.
    Returns (H_matrix, warped_image).
    """
    pts = table_detection.order_quad_points(np.array(src_points, dtype=np.float32))
    return _compute_homography_from_points(image, pts, dst_size)


def run_manual_point_selector(image: np.ndarray) -> np.ndarray:
    """
    Open a resizable OpenCV window and collect 4 corner clicks from the user.

    Returns (4, 2) float32 array in click order.
    Only called in interactive CLI mode.
    """
    points: list = []
    display = image.copy()
    window = "Click 4 table corners (TL, TR, BR, BL) — press Q when done"

    def _on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x, y])
            cv2.circle(display, (x, y), 6, (0, 255, 0), -1)
            if len(points) > 1:
                cv2.line(display, tuple(points[-2]), tuple(points[-1]), (0, 255, 0), 2)
            cv2.imshow(window, display)
            logger.info("Point %d: (%d, %d)", len(points), x, y)

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.imshow(window, display)
    cv2.setMouseCallback(window, _on_click)

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q") or (key == 13 and len(points) == 4):
            break
        if len(points) == 4:
            break

    cv2.destroyWindow(window)

    if len(points) != 4:
        raise HomographyError(f"Expected 4 points, got {len(points)}")

    return np.array(points, dtype=np.float32)


def warp_point(
    point: Tuple[float, float],
    H: np.ndarray,
) -> Tuple[float, float]:
    """Apply homography matrix H to a single (x, y) point."""
    pt = np.array([[[point[0], point[1]]]], dtype=np.float32)
    warped = cv2.perspectiveTransform(pt, H)
    return float(warped[0, 0, 0]), float(warped[0, 0, 1])


# ── Internal ───────────────────────────────────────────────────────────────────

def _compute_homography_from_points(
    image: np.ndarray,
    src_pts: np.ndarray,  # (4,2) float32, TL→TR→BR→BL
    dst_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    w, h = dst_size
    dst_pts = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        raise HomographyError("cv2.findHomography returned None")

    warped = cv2.warpPerspective(image, H, dst_size)
    warped = preprocessing.preprocess_for_detection(warped)
    logger.info("Homography computed, warped image shape=%s", warped.shape)
    return H, warped
