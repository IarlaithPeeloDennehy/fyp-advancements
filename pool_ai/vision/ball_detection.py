"""Detect pool balls in a top-down warped table image via HSV colour segmentation."""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from pool_ai import config

logger = logging.getLogger(__name__)

# Minimum distance from any image edge for a valid ball centre.
# Balls detected within this margin are almost certainly reflections or cushion artefacts.
_BORDER_MARGIN = config.BORDER_THICKNESS + config.BALL_RADIUS


@dataclass
class DetectedBall:
    center: Tuple[float, float]
    color: str           # "red" | "yellow" | "white"
    area: float
    confidence: float    # 0-1; ratio of actual area to expected ball area


def detect_balls(warped_image: np.ndarray) -> List[DetectedBall]:
    """
    Run HSV colour segmentation for all three ball colours.

    White ball gets an enhanced fallback via HoughCircles if standard
    segmentation finds nothing (fixes PoolTest6.ipynb failure case).
    """
    hsv = cv2.cvtColor(warped_image, cv2.COLOR_BGR2HSV)

    red    = _detect_color_balls(hsv, config.HSV_RED_LOWER,    config.HSV_RED_UPPER,    "red",    config.MIN_AREA_RED,    config.MAX_AREA_BALL)
    yellow = _detect_color_balls(hsv, config.HSV_YELLOW_LOWER, config.HSV_YELLOW_UPPER, "yellow", config.MIN_AREA_YELLOW, config.MAX_AREA_BALL)
    white  = _detect_color_balls(hsv, config.HSV_WHITE_LOWER,  config.HSV_WHITE_UPPER,  "white",  config.MIN_AREA_WHITE,  config.MAX_AREA_BALL)

    h, w = warped_image.shape[:2]

    # Filter white candidates to remove border-area false positives
    best_white = select_white_ball(white, image_width=w, image_height=h)
    if best_white is not None:
        white = [best_white]
    else:
        # No valid white ball from HSV — try Hough
        logger.info("Trying Hough fallback for white ball")
        other_centers = [b.center for b in red + yellow]
        fallback = detect_white_ball_enhanced(hsv, other_centers)
        if fallback and _is_inside_margin(fallback.center, w, h):
            white = [fallback]
            logger.info("Hough fallback found white ball at %s", fallback.center)
        else:
            white = []
            logger.warning("White ball not detected by any method")

    logger.info("Detected: %d red, %d yellow, %d white", len(red), len(yellow), len(white))
    return red + yellow + white


def _is_inside_margin(center: Tuple[float, float], w: int, h: int) -> bool:
    margin = _BORDER_MARGIN
    return (margin <= center[0] <= w - margin and
            margin <= center[1] <= h - margin)


def select_white_ball(
    white_candidates: List["DetectedBall"],
    image_width: int = config.TABLE_WIDTH,
    image_height: int = config.TABLE_HEIGHT,
) -> Optional["DetectedBall"]:
    """
    From a list of white ball candidates, return the best one.

    Filters out candidates within the border margin (false positives from
    cushion reflections). If multiple valid candidates remain, keeps the
    highest-confidence one.

    Returns None if no valid candidate survives filtering.
    """
    margin = _BORDER_MARGIN
    valid = [
        b for b in white_candidates
        if (margin <= b.center[0] <= image_width  - margin and
            margin <= b.center[1] <= image_height - margin)
    ]

    if not valid:
        logger.warning(
            "All %d white ball candidates were within the border margin (false positives). "
            "Will fall back to manual selection.",
            len(white_candidates),
        )
        return None

    if len(valid) > 1:
        valid.sort(key=lambda b: b.confidence, reverse=True)
        logger.warning(
            "Multiple valid white ball candidates — keeping highest-confidence at %s",
            valid[0].center,
        )

    return valid[0]


def pick_white_ball_manually(warped_image: np.ndarray) -> Optional[Tuple[float, float]]:
    """
    Open a cv2 window and ask the user to click the white ball.

    Returns (x, y) of the click, or None if the user closes without clicking.
    Only called when automatic detection fails or is ambiguous.
    """
    clicked: list = []
    display = warped_image.copy()
    window = "White ball not found — click it (any key to confirm, Q to skip)"

    def _on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.clear()
            clicked.append((float(x), float(y)))
            # Draw a marker so the user can see their click
            tmp = warped_image.copy()
            cv2.circle(tmp, (x, y), config.BALL_RADIUS, (0, 255, 0), 2)
            cv2.circle(tmp, (x, y), 3, (0, 255, 0), -1)
            cv2.imshow(window, tmp)

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.imshow(window, display)
    cv2.setMouseCallback(window, _on_click)

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            break
        if key != 255 and clicked:  # any key other than q confirms
            break

    cv2.destroyWindow(window)
    return clicked[0] if clicked else None


def detect_white_ball_enhanced(
    hsv: np.ndarray,
    other_ball_positions: List[Tuple[float, float]],
) -> Optional[DetectedBall]:
    """
    Fallback white ball detector using HoughCircles on the brightness (V) channel.

    Excludes positions already occupied by detected coloured balls.
    """
    v_channel = hsv[:, :, 2]
    # Only look in high-brightness regions
    _, bright_mask = cv2.threshold(v_channel, 200, 255, cv2.THRESH_BINARY)
    v_masked = cv2.bitwise_and(v_channel, bright_mask)
    v_blurred = cv2.GaussianBlur(v_masked, (9, 9), 2)

    circles = cv2.HoughCircles(
        v_blurred,
        cv2.HOUGH_GRADIENT,
        dp=config.HOUGH_DP,
        minDist=config.HOUGH_MIN_DIST,
        param1=config.HOUGH_PARAM1,
        param2=config.HOUGH_PARAM2,
        minRadius=config.HOUGH_MIN_RADIUS,
        maxRadius=config.HOUGH_MAX_RADIUS,
    )

    if circles is None:
        return None

    circles = np.round(circles[0]).astype(int)
    min_sep = config.BALL_RADIUS * 1.5

    for (x, y, r) in circles:
        center = (float(x), float(y))
        # Skip if this position overlaps a known coloured ball
        too_close = any(
            np.hypot(center[0] - ox, center[1] - oy) < min_sep
            for ox, oy in other_ball_positions
        )
        if not too_close:
            area = float(np.pi * r * r)
            return DetectedBall(
                center=center,
                color="white",
                area=area,
                confidence=_compute_confidence(area),
            )

    return None


# ── Internal helpers ────────────────────────────────────────────────────────────

def _detect_color_balls(
    hsv: np.ndarray,
    lower: list,
    upper: list,
    color_name: str,
    min_area: int,
    max_area: int,
) -> List[DetectedBall]:
    """HSV mask → morphological close → contours → aspect-ratio filter → centroid."""
    lower_np = np.array(lower, dtype=np.uint8)
    upper_np = np.array(upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_np, upper_np)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    balls: List[DetectedBall] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if h == 0:
            continue
        aspect = w / h
        if not (config.ASPECT_RATIO_MIN <= aspect <= config.ASPECT_RATIO_MAX):
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        balls.append(DetectedBall(
            center=(cx, cy),
            color=color_name,
            area=area,
            confidence=_compute_confidence(area),
        ))

    return balls


def _compute_confidence(area: float) -> float:
    """1 − relative deviation from expected ball area, clamped to [0, 1]."""
    expected = config.EXPECTED_BALL_AREA
    return float(max(0.0, 1.0 - abs(area - expected) / expected))
