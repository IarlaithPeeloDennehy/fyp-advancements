"""Single source of truth for all numeric constants. Import from here; hardcode nowhere else."""

# ── Table geometry (post-homography normalised space) ──────────────────────────
TABLE_WIDTH: int = 800
TABLE_HEIGHT: int = 600
BORDER_THICKNESS: int = 20
BALL_RADIUS: int = 20
POCKET_RADIUS: int = 30

# ── Physics ────────────────────────────────────────────────────────────────────
STATIC_FRICTION: float = 0.002
ROLLING_FRICTION: float = 0.003
RESTITUTION: float = 0.95        # ball-ball coefficient of elasticity
WALL_RESTITUTION: float = 0.75   # cushion absorption
VELOCITY_THRESHOLD: float = 0.05  # below this speed a ball is considered stopped
MAX_SIM_STEPS: int = 5000         # hard cap per simulation run

# ── Vision — HSV colour ranges (OpenCV: H 0-179, S 0-255, V 0-255) ─────────────
HSV_GREEN_LOWER = [50, 100, 100]
HSV_GREEN_UPPER = [70, 255, 255]

HSV_RED_LOWER  = [0,  100, 100]
HSV_RED_UPPER  = [10, 255, 255]

HSV_YELLOW_LOWER = [20, 100, 100]
HSV_YELLOW_UPPER = [30, 255, 255]

HSV_WHITE_LOWER = [0,   0,  200]
HSV_WHITE_UPPER = [180, 30, 255]

# Minimum contour area (px²) for each ball colour
MIN_AREA_RED:    int = 150
MIN_AREA_YELLOW: int = 150
MIN_AREA_WHITE:  int = 100
# Maximum area keeps large green reflections from being classified as balls
MAX_AREA_BALL:   int = 6000

# Valid aspect-ratio range for a detected ball contour
ASPECT_RATIO_MIN: float = 0.5
ASPECT_RATIO_MAX: float = 2.0

# Expected ball area for confidence scoring  π × r²
EXPECTED_BALL_AREA: float = 3.14159 * BALL_RADIUS ** 2

# HoughCircles parameters for white-ball fallback detector
HOUGH_DP:         float = 1.2
HOUGH_MIN_DIST:   float = BALL_RADIUS * 1.5
HOUGH_PARAM1:     float = 80.0   # upper Canny threshold
HOUGH_PARAM2:     float = 25.0   # accumulator threshold
HOUGH_MIN_RADIUS: int   = int(BALL_RADIUS * 0.5)
HOUGH_MAX_RADIUS: int   = int(BALL_RADIUS * 1.8)

# ── Shot generation ────────────────────────────────────────────────────────────
ANGLE_STEP_DEG:       float = 1.0
POWER_LEVELS:         list  = [6.0, 10.0, 14.0]
ANGLE_FINE_STEP_DEG:  float = 0.1   # binary-search precision for margin-of-error
MARGIN_SEARCH_WIDTH:  float = 12.0  # ±degrees to search around a successful angle

# ── Pocket positions — 6 pockets as (x_fraction, y_fraction) of table dims ────
# Order: TL, TC, TR, BL, BC, BR
# Top-centre y uses border_thickness not 2.5 (notebook bug fix)
POCKET_RELATIVE_POSITIONS: list = [
    (0.025, 0.033),   # top-left
    (0.500, 0.033),   # top-centre  (y fixed: was 2.5/600≈0.004 → off-screen)
    (0.975, 0.033),   # top-right
    (0.025, 0.967),   # bottom-left
    (0.500, 0.967),   # bottom-centre
    (0.975, 0.967),   # bottom-right
]

# ── Sharpening kernel (from pool04.ipynb cell 3) ────────────────────────────────
SHARPENING_KERNEL = [
    [-1, -1, -1],
    [-1,  9, -1],
    [-1, -1, -1],
]

# ── Logging ────────────────────────────────────────────────────────────────────
LOG_LEVEL: str = "INFO"
