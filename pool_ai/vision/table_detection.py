"""Detect the pool table surface and extract its four corner points."""

import logging
from typing import Optional

import cv2
import numpy as np

from pool_ai import config

logger = logging.getLogger(__name__)


def detect_table_contour(image: np.ndarray) -> Optional[np.ndarray]:
    """
    HSV-mask for green felt, morphological close, return largest contour.

    Returns (N,1,2) int32 contour array or None if no green region found.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower = np.array(config.HSV_GREEN_LOWER, dtype=np.uint8)
    upper = np.array(config.HSV_GREEN_UPPER, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        logger.warning("No green contours found — table not detected")
        return None

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    logger.debug("Largest green contour area=%.0f", area)

    # Reject tiny blobs (< 1% of image area)
    h, w = image.shape[:2]
    if area < 0.01 * h * w:
        logger.warning("Green region too small (%.0f px²) — possibly wrong image", area)
        return None

    return largest


def get_table_bounding_quad(contour: np.ndarray) -> Optional[np.ndarray]:
    """
    Approximate contour with a polygon; require exactly 4 vertices.

    Returns (4, 2) float32 array ordered TL→TR→BR→BL, or None.
    Falls back to convex-hull approach when approxPolyDP gives >4 points.
    """
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

    if len(approx) == 4:
        pts = approx.reshape(4, 2).astype(np.float32)
        logger.debug("approxPolyDP gave clean 4-corner quad")
        return order_quad_points(pts)

    # Fallback: convex hull → select 4 extremal points
    logger.debug("approxPolyDP gave %d points — trying convex hull fallback", len(approx))
    hull = cv2.convexHull(contour)
    hull_pts = hull.reshape(-1, 2).astype(np.float32)

    if len(hull_pts) < 4:
        logger.warning("Convex hull has fewer than 4 points")
        return None

    # Pick the 4 points that form the largest-area quadrilateral
    quad = _largest_quad_from_hull(hull_pts)
    if quad is None:
        return None
    return order_quad_points(quad)


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """
    Re-order 4 points into canonical form: TL, TR, BR, BL.

    Algorithm: TL has smallest x+y sum, BR has largest, TR has largest x-y, BL smallest.
    """
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).flatten()

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]    # TL
    ordered[2] = pts[np.argmax(s)]    # BR
    ordered[1] = pts[np.argmin(diff)] # TR
    ordered[3] = pts[np.argmax(diff)] # BL
    return ordered


# ── Internal helpers ────────────────────────────────────────────────────────────

def _largest_quad_from_hull(hull_pts: np.ndarray) -> Optional[np.ndarray]:
    """
    Select the 4-point subset of hull_pts that maximises quadrilateral area.
    Only feasible for small hull sizes (typical: 4-12 points).
    """
    from itertools import combinations

    n = len(hull_pts)
    if n > 20:
        # Too many points — use bounding-box corners as approximation
        x_min, y_min = hull_pts.min(axis=0)
        x_max, y_max = hull_pts.max(axis=0)
        return np.array([
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max],
        ], dtype=np.float32)

    best_area = 0.0
    best_quad = None
    for combo in combinations(range(n), 4):
        quad = hull_pts[list(combo)]
        area = _quad_area(quad)
        if area > best_area:
            best_area = area
            best_quad = quad

    return best_quad


def _quad_area(pts: np.ndarray) -> float:
    """Shoelace formula for polygon area."""
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
