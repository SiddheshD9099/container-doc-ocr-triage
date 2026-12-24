from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import cv2
import numpy as np


@dataclass
class QualityReport:
    blur_score: float
    brightness_mean: float
    glare_ratio: float
    document_detected: bool
    skew_angle_deg: float
    warnings: List[str] = field(default_factory=list)

    @property
    def is_unreadable(self) -> bool:
        return (not self.document_detected) and self.blur_score < 25.0


@dataclass
class PreprocessResult:
    warped_bgr: np.ndarray
    ocr_ready: np.ndarray
    quality: QualityReport


def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(max(width_a, width_b)), 100)

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(max(height_a, height_b)), 100)

    dst = np.array(
        [
            [0.0, 0.0],
            [max_width - 1.0, 0.0],
            [max_width - 1.0, max_height - 1.0],
            [0.0, max_height - 1.0],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def detect_document_quad(bgr: np.ndarray) -> Tuple[np.ndarray | None, float]:
    h, w = bgr.shape[:2]
    img_area = float(h * w)
    if img_area <= 0:
        return None, 0.0

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.18 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(4, 2).astype(np.float32)
            coverage = area / img_area
            return pts, coverage

    return None, 0.0


def estimate_skew_angle(gray: np.ndarray) -> float:
    # Detect dark ink pixels against light background to measure document rotation.
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if coords.shape[0] < 200:
        return 0.0

    rect = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))
    angle = rect[-1]
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0

    if abs(angle) > 15.0:
        return 0.0
    return float(angle)


def rotate_bound(image: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 0.35:
        return image
    (h, w) = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])

    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]

    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def reduce_glare_and_shadows(gray: np.ndarray) -> np.ndarray:
    # Morphological background estimate normalizes uneven depot lighting & glare.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    normalized = cv2.divide(gray.astype(np.float32), np.maximum(background.astype(np.float32), 1.0), scale=255.0)
    return np.clip(normalized, 0, 255).astype(np.uint8)


def preprocess_document(
    bgr: np.ndarray,
    blur_laplacian_min: float = 80.0,
    low_light_mean_min: float = 65.0,
    glare_clip_ratio_max: float = 0.08,
) -> PreprocessResult:
    if bgr is None or bgr.size == 0:
        raise ValueError("Input image is empty.")

    quad, _ = detect_document_quad(bgr)
    doc_detected = quad is not None
    warped = four_point_transform(bgr, quad) if quad is not None else bgr.copy()

    gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    skew_angle = estimate_skew_angle(gray_warped)
    warped = rotate_bound(warped, skew_angle)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # Measure raw document quality BEFORE morphological flattening / adaptive thresholding.
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness_mean = float(np.mean(gray))
    glare_ratio = float(np.mean(gray >= 253))

    warnings: List[str] = []
    if not doc_detected:
        warnings.append("no_quad_contour_fallback_full_frame")
    if blur_score < blur_laplacian_min:
        warnings.append(f"blurry_image(lap_var={blur_score:.1f})")
    if brightness_mean < low_light_mean_min:
        warnings.append(f"low_light(mean={brightness_mean:.1f})")
    if glare_ratio > glare_clip_ratio_max:
        warnings.append(f"glare_clipping(ratio={glare_ratio:.3f})")

    flattened = reduce_glare_and_shadows(gray)
    ocr_ready = cv2.adaptiveThreshold(
        flattened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15,
    )

    quality = QualityReport(
        blur_score=blur_score,
        brightness_mean=brightness_mean,
        glare_ratio=glare_ratio,
        document_detected=doc_detected,
        skew_angle_deg=skew_angle,
        warnings=warnings,
    )
    return PreprocessResult(warped_bgr=warped, ocr_ready=ocr_ready, quality=quality)