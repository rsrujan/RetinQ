"""Experimental RGB crop policy. Bounds are (left, top, right, bottom), end-exclusive."""
from dataclasses import dataclass
import cv2
import numpy as np

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class CropDecision:
    bounds: Box
    reason: str
    reduction_5: float | None
    reduction_10: float | None
    disagreement_pct: float | None


def _bounds(gray: np.ndarray, threshold: int, margin: int) -> Box | None:
    height, width = gray.shape
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    main = max(contours, key=cv2.contourArea)
    if cv2.contourArea(main) <= 0:
        return None
    x, y, w, h = cv2.boundingRect(main)
    return (max(0, x - margin), max(0, y - margin),
            min(width, x + w + margin), min(height, y + h + margin))


def area(box: Box) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def disagreement(a: Box, b: Box, frame_area: int) -> float:
    """Percentage of the full frame inside exactly one of the two boxes."""
    overlap = (max(a[0], b[0]), max(a[1], b[1]),
               min(a[2], b[2]), min(a[3], b[3]))
    return 100 * (area(a) + area(b) - 2 * area(overlap)) / frame_area


def decide_crop(rgb: np.ndarray, margin: int = 10) -> CropDecision:
    """Accept uint8 RGB. Keep the full image when either candidate is unreliable.

    The 5% disagreement and 30% reduction limits are exploratory review rules.
    These checks cannot detect errors common to both thresholds.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3
            or rgb.dtype != np.uint8 or rgb.size == 0):
        raise ValueError("Expected a nonempty H x W x 3 uint8 RGB array")
    if not isinstance(margin, int) or margin < 0:
        raise ValueError("margin must be a nonnegative integer")
    h, w = rgb.shape[:2]
    full = (0, 0, w, h)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    a = _bounds(gray, 5, margin)
    b = _bounds(gray, 10, margin)
    r5 = None if a is None else 100 * (1 - area(a) / (w * h))
    r10 = None if b is None else 100 * (1 - area(b) / (w * h))
    if a is None or b is None:
        return CropDecision(full, "review_no_contour", r5, r10, None)
    delta = disagreement(a, b, w * h)
    if delta > 5:
        return CropDecision(full, "review_disagreement", r5, r10, delta)
    if max(r5, r10) > 30:
        return CropDecision(full, "review_large_crop", r5, r10, delta)
    reason = "unchanged" if a == full else "crop_t5"
    return CropDecision(a, reason, r5, r10, delta)


def crop_rgb(rgb: np.ndarray, margin: int = 10) -> tuple[np.ndarray, CropDecision]:
    decision = decide_crop(rgb, margin)
    x1, y1, x2, y2 = decision.bounds
    return rgb[y1:y2, x1:x2].copy(), decision
