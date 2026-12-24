from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import List, Optional
import cv2
import numpy as np
from PIL import Image
from pdf2image import convert_from_path
import pytesseract


@dataclass
class PageOcrResult:
    page_number: int
    text: str
    mean_confidence: float
    elapsed_ms: float


@dataclass
class DocumentOcrResult:
    source_path: Path
    pages: List[PageOcrResult]
    full_text: str
    mean_confidence: float
    total_elapsed_ms: float


def configure_tesseract(tesseract_cmd: str = "") -> None:
    if tesseract_cmd and tesseract_cmd.strip():
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd.strip()


def load_source_images(path: Path, dpi: int = 250) -> List[np.ndarray]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pil_pages = convert_from_path(str(path), dpi=dpi)
        images: List[np.ndarray] = []
        for pil_img in pil_pages:
            rgb = np.array(pil_img.convert("RGB"))
            images.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return images

    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Unable to read image or PDF: {path}")
    return [bgr]


def run_tesseract_on_image(
    image: np.ndarray,
    lang: str = "eng",
    psm_modes: Optional[List[int]] = None,
) -> tuple[str, float]:
    modes = psm_modes or [6]
    pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image)

    best_text = ""
    best_conf = -1.0

    for psm in modes:
        config = f"--oem 3 --psm {psm}"
        data = pytesseract.image_to_data(pil_img, lang=lang, config=config, output_type=pytesseract.Output.DICT)
        confs: List[float] = []
        words: List[str] = []
        for raw_conf, raw_text in zip(data.get("conf", []), data.get("text", [])):
            txt = (raw_text or "").strip()
            if txt:
                words.append(txt)
            try:
                c = float(raw_conf)
                if c >= 0:
                    confs.append(c)
            except (TypeError, ValueError):
                continue

        text = pytesseract.image_to_string(pil_img, lang=lang, config=config).strip()
        mean_conf = float(np.mean(confs)) if confs else 0.0
        score = mean_conf + min(len(words), 50) * 0.1
        if score > best_conf:
            best_conf = score
            best_text = text

    return best_text, max(best_conf, 0.0)


def ocr_document(
    path: Path,
    lang: str = "eng",
    psm_modes: Optional[List[int]] = None,
    dpi: int = 250,
    tesseract_cmd: str = "",
) -> DocumentOcrResult:
    configure_tesseract(tesseract_cmd)
    t0 = time.perf_counter()
    pages_bgr = load_source_images(path, dpi=dpi)

    page_results: List[PageOcrResult] = []
    for idx, img in enumerate(pages_bgr, start=1):
        pt0 = time.perf_counter()
        text, conf = run_tesseract_on_image(img, lang=lang, psm_modes=psm_modes)
        elapsed_ms = (time.perf_counter() - pt0) * 1000.0
        page_results.append(
            PageOcrResult(
                page_number=idx,
                text=text,
                mean_confidence=conf,
                elapsed_ms=elapsed_ms,
            )
        )

    full_text = "\n\n--- PAGE BREAK ---\n\n".join(p.text for p in page_results)
    mean_conf = float(np.mean([p.mean_confidence for p in page_results])) if page_results else 0.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    return DocumentOcrResult(
        source_path=path,
        pages=page_results,
        full_text=full_text,
        mean_confidence=mean_conf,
        total_elapsed_ms=total_ms,
    )