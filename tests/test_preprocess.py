import cv2
import numpy as np
from src.preprocess import preprocess_document


def test_preprocess_warps_tilted_document():
    canvas = np.full((900, 1200, 3), 50, dtype=np.uint8)
    src_pts = np.array([[220, 160], [980, 210], [1050, 740], [160, 700]], dtype=np.float32)
    cv2.fillPoly(canvas, [src_pts.astype(np.int32)], (245, 245, 245))
    cv2.putText(canvas, "GATE-IN REPAIR ESTIMATE", (320, 340), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
    cv2.putText(canvas, "MSKU9070323  TOTAL $420.50", (320, 460), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)

    res = preprocess_document(canvas)
    assert res.quality.document_detected is True
    assert res.ocr_ready.shape[:2] == res.warped_bgr.shape[:2]
    assert res.quality.blur_score > 80.0