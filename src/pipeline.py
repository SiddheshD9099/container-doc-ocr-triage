from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import List
import cv2
import numpy as np
import yaml

from src.audit_store import AuditRecord, AuditStore
from src.ocr_engine import configure_tesseract, load_source_images, run_tesseract_on_image
from src.parser import parse_document_text
from src.preprocess import preprocess_document
from src.triage import evaluate_triage


SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".pdf"}


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float64), q))


def run_pipeline(input_dir: Path, config_path: Path) -> None:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ocr_cfg = cfg["ocr"]
    qual_cfg = cfg["quality"]
    tri_cfg = cfg["triage"]
    path_cfg = cfg["paths"]

    configure_tesseract(ocr_cfg.get("tesseract_cmd", ""))
    store = AuditStore(Path(path_cfg["db_path"]))

    files = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
    if not files:
        raise SystemExit(f"No supported documents found in {input_dir}")

    latencies_ms: List[float] = []
    out_pages_dir = Path("data/outputs/pages")
    out_pages_dir.mkdir(parents=True, exist_ok=True)

    for src_path in files:
        t0 = time.perf_counter()
        pages = load_source_images(src_path, dpi=int(qual_cfg.get("target_dpi", 250)))

        page_texts: List[str] = []
        page_confs: List[float] = []
        worst_quality = None

        for p_idx, page_bgr in enumerate(pages, start=1):
            prep = preprocess_document(
                page_bgr,
                blur_laplacian_min=float(qual_cfg["blur_laplacian_min"]),
                low_light_mean_min=float(qual_cfg["low_light_mean_min"]),
                glare_clip_ratio_max=float(qual_cfg["glare_clip_ratio_max"]),
            )
            cv2.imwrite(str(out_pages_dir / f"{src_path.stem}_p{p_idx}_warped.png"), prep.warped_bgr)
            cv2.imwrite(str(out_pages_dir / f"{src_path.stem}_p{p_idx}_ocr.png"), prep.ocr_ready)

            text, conf = run_tesseract_on_image(
                prep.ocr_ready,
                lang=str(ocr_cfg.get("lang", "eng")),
                psm_modes=list(ocr_cfg.get("psm_modes", [6, 4])),
            )
            page_texts.append(text)
            page_confs.append(conf)

            if worst_quality is None or prep.quality.blur_score < worst_quality.blur_score:
                worst_quality = prep.quality

        assert worst_quality is not None
        full_text = "\n\n".join(page_texts)
        mean_conf = float(np.mean(page_confs)) if page_confs else 0.0
        parsed = parse_document_text(full_text, total_tolerance_abs=float(tri_cfg["total_tolerance_abs"]))
        decision = evaluate_triage(
            quality=worst_quality,
            parsed=parsed,
            ocr_confidence=mean_conf,
            auto_accept_min_conf=float(tri_cfg["auto_accept_min_conf"]),
            require_valid_iso6346_for_auto=bool(tri_cfg["require_valid_iso6346_for_auto"]),
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        record = AuditRecord(
            doc_id=src_path.stem,
            source_path=str(src_path),
            doc_type=parsed.doc_type,
            container_id=parsed.primary_container_id,
            iso6346_valid=parsed.iso6346_valid,
            dates=parsed.dates,
            line_items_count=len(parsed.line_items),
            line_items_sum=parsed.line_items_sum,
            declared_total=parsed.declared_total,
            total_matches_items=parsed.total_matches_items,
            ocr_confidence=mean_conf,
            blur_score=worst_quality.blur_score,
            brightness_mean=worst_quality.brightness_mean,
            glare_ratio=worst_quality.glare_ratio,
            elapsed_ms=elapsed_ms,
            triage_status=decision.status,
            triage_reasons=decision.reasons,
        )
        store.upsert_record(record)
        print(
            f"[{decision.status}] {src_path.name} -> container={parsed.primary_container_id} "
            f"total={parsed.declared_total} conf={mean_conf:.1f} ms={elapsed_ms:.1f} reasons={decision.reasons}"
        )

    store.export_csv_and_html(Path(path_cfg["csv_path"]), Path(path_cfg["html_path"]))
    summary = {
        "documents_processed": len(files),
        "latency_p50_ms": round(_percentile(latencies_ms, 50), 2),
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 2),
    }
    Path("reports/benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Benchmark:", json.dumps(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Container Document & Repair-Estimate OCR Triage Pipeline.")
    parser.add_argument("--input-dir", default="data/samples")
    parser.add_argument("--config", default="configs/triage.yaml")
    args = parser.parse_args()
    run_pipeline(Path(args.input_dir), Path(args.config))


if __name__ == "__main__":
    main()