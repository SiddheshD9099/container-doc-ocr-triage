from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from src.parser import compute_iso6346_check_digit


def _render_doc_image(lines: list[str], width: int = 1100, height: int = 780) -> np.ndarray:
    img = np.full((height, width, 3), 248, dtype=np.uint8)
    y = 75
    for idx, line in enumerate(lines):
        scale = 1.05 if idx == 0 else 0.78
        thickness = 2 if idx == 0 else 2
        cv2.putText(img, line, (65, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), thickness)
        y += 68 if idx == 0 else 56
    return img


def _apply_perspective(doc: np.ndarray, tilt_px: int = 90) -> np.ndarray:
    h, w = doc.shape[:2]
    canvas = np.full((h + 240, w + 240, 3), 45, dtype=np.uint8)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = np.array(
        [
            [120 + tilt_px, 110],
            [120 + w - tilt_px, 135],
            [120 + w - 20, 110 + h],
            [120 + 20, 110 + h - 25],
        ],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(doc, M, (canvas.shape[1], canvas.shape[0]))
    mask = (warped.sum(axis=2) > 0).astype(np.uint8)[:, :, None]
    return np.where(mask == 1, warped, canvas)


def main() -> None:
    out_dir = Path("data/samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    valid_cd = compute_iso6346_check_digit("CSQU305438")
    valid_id = f"CSQU305438{valid_cd}"

    good_lines = [
        "EOS DEPOT REPAIR ESTIMATE",
        "Date: 2026-12-24",
        f"Container: {valid_id}",
        "CORRUGATED PANEL PATCH     220.00",
        "DOOR GASKET REPLACE        180.50",
        "SUBTOTAL                   400.50",
        "GRAND TOTAL                $400.50",
    ]
    good_img = _apply_perspective(_render_doc_image(good_lines), tilt_px=65)
    cv2.imwrite(str(out_dir / "estimate_valid_skewed.png"), good_img)

    bad_cd = (valid_cd + 2) % 10
    mismatch_lines = [
        "GATE-IN REPAIR ESTIMATE",
        "Date: 2026-12-24",
        f"Container: CSQU305438{bad_cd}",
        "CORNER CASTING WELD        310.00",
        "SUBTOTAL                   310.00",
        "GRAND TOTAL                $590.00",
    ]
    mismatch_img = _render_doc_image(mismatch_lines)
    mismatch_img = cv2.GaussianBlur(mismatch_img, (11, 11), 0)
    cv2.imwrite(str(out_dir / "estimate_review_blur_mismatch.png"), mismatch_img)

    blank_img = np.full((600, 800, 3), 12, dtype=np.uint8)
    cv2.imwrite(str(out_dir / "scan_failed_dark.png"), blank_img)
    print(f"Wrote sample images to {out_dir}")


if __name__ == "__main__":
    main()