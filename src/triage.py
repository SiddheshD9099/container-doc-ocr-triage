from __future__ import annotations

from dataclasses import dataclass
from typing import List
from src.parser import ParsedDocument
from src.preprocess import QualityReport


@dataclass
class TriageDecision:
    status: str  # AUTO_ACCEPT | HUMAN_REVIEW | FAILED_SCAN
    reasons: List[str]
    confidence_score: float


def evaluate_triage(
    quality: QualityReport,
    parsed: ParsedDocument,
    ocr_confidence: float,
    auto_accept_min_conf: float = 82.0,
    require_valid_iso6346_for_auto: bool = True,
) -> TriageDecision:
    reasons: List[str] = []

    has_any_text = bool(
        parsed.container_ids or parsed.dates or parsed.line_items or parsed.declared_total is not None
    )
    if (quality.brightness_mean < 25.0 and not has_any_text) or (ocr_confidence < 25.0 and not has_any_text):
        reasons.append("unreadable_document_or_no_extractable_fields")
        return TriageDecision(status="FAILED_SCAN", reasons=reasons, confidence_score=round(ocr_confidence, 2))

    if ocr_confidence < auto_accept_min_conf:
        reasons.append(f"ocr_confidence_below_{auto_accept_min_conf:.1f}")

    for w in quality.warnings:
        if w != "no_quad_contour_fallback_full_frame":
            reasons.append(w)

    if require_valid_iso6346_for_auto:
        if not parsed.container_ids:
            reasons.append("missing_iso6346_container_id")
        elif not parsed.iso6346_valid:
            reasons.append("invalid_iso6346_check_digit")

    if parsed.total_matches_items is False:
        reasons.append("line_items_total_mismatch")

    status = "AUTO_ACCEPT" if not reasons else "HUMAN_REVIEW"
    return TriageDecision(status=status, reasons=reasons, confidence_score=round(ocr_confidence, 2))