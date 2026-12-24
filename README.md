# Container Document & Repair-Estimate OCR Triage

EOS Advantage-aligned document scanner and OCR triage pipeline for shipping container gate-in/gate-out slips, inspection sheets, and repair estimates.

## Architecture

- **Perspective & Quality Preprocessing (`src/preprocess.py`)**: 4-point homography warp, deskewing, morphological glare/shadow flattening, adaptive thresholding, and blur/low-light/glare checks.
- **OCR Engine (`src/ocr_engine.py`)**: Multi-page PDF rasterization (`pdf2image`/Poppler) + Tesseract OCR (`pytesseract`) with confidence scoring.
- **NLP / Validation Parser (`src/parser.py`)**: ISO 6346 container ID check-digit validation, dates, line items, and subtotal/total reconciliation.
- **Confidence-Gated Triage (`src/triage.py`)**: `AUTO_ACCEPT`, `HUMAN_REVIEW`, and `FAILED_SCAN`.
- **Audit Store & Reviewer CLI (`src/audit_store.py`, `src/review_cli.py`)**: SQLite audit log, CSV/HTML report export, and manual override sign-off.

## Local CPU Benchmark (Windows, 16 GB RAM)

- Sample run (`data/samples`, 3 documents): `p50 = 1082.51 ms`, `p95 = 1606.57 ms` (see `reports/benchmark_summary.json` after running the pipeline).

## Quickstart (Git Bash)

```bash
source .venv/Scripts/activate
python -m scripts.generate_samples
python -m src.pipeline --input-dir data/samples --config configs/triage.yaml
python -m src.review_cli --list
python -m src.review_cli --doc-id estimate_review_blur_mismatch --status APPROVED --notes "Verified manually against gate log"
pytest -q
```
