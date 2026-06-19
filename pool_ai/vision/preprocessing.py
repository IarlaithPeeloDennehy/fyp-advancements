"""Image loading and basic preprocessing utilities."""

import logging
import numpy as np
import cv2

from pool_ai import config

logger = logging.getLogger(__name__)


def load_image(path: str) -> np.ndarray:
    """Load image from path, raise on failure."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    logger.debug("Loaded image %s shape=%s", path, img.shape)
    return img


def resize_image(
    image: np.ndarray,
    max_dim: int = 1200,
) -> np.ndarray:
    """Downscale image so its largest dimension is at most max_dim, preserving aspect ratio."""
    h, w = image.shape[:2]
    scale = min(max_dim / h, max_dim / w, 1.0)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        logger.debug("Resized to %dx%d", new_w, new_h)
    return image


def apply_gaussian_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def convert_to_hsv(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to HSV."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def apply_sharpening(image: np.ndarray) -> np.ndarray:
    """Apply the unsharp-mask kernel extracted from pool04.ipynb."""
    kernel = np.array(config.SHARPENING_KERNEL, dtype=np.float32)
    return cv2.filter2D(image, -1, kernel)


def apply_histogram_equalisation(image: np.ndarray) -> np.ndarray:
    """Equalise value channel in HSV space to normalise brightness across images."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def preprocess_for_detection(image: np.ndarray) -> np.ndarray:
    """Full preprocessing chain: blur → equalise → sharpen.  Returns BGR image."""
    image = apply_gaussian_blur(image)
    image = apply_histogram_equalisation(image)
    image = apply_sharpening(image)
    return image
