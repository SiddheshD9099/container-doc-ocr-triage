from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import List, Optional, Tuple


ISO6346_RE = re.compile(r"\b([A-Z]{3}[UJZ]\d{6})(\d?)\b")
DATE_RES = [
    re.compile(r"\b(20\d{2}[-/]\d{1,2}[-/]\d{1,2})\b"),
    re.compile(r"\b(\d{1,2}[-/]\d{1,2}[-/](?:20\d{2}|\d{2}))\b"),
    re.compile(
        r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+20\d{2})\b",
        re.IGNORECASE,
    ),
]
CURRENCY_NUM_RE = re.compile(r"(?:USD|INR|EUR|\$|₹|€)?\s*([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})|[0-9]+\.[0-9]{2})")
LINE_ITEM_RE = re.compile(r"^\s*([A-Z0-9][A-Z0-9\-/ ]{2,42}?)\s+[\$₹€]?\s*([0-9]+(?:,[0-9]{3})*\.[0-9]{2})\s*$")

LETTER_VALUES = {
    "A": 10, "B": 12, "C": 13, "D": 14, "E": 15, "F": 16, "G": 17, "H": 18, "I": 19,
    "J": 20, "K": 21, "L": 23, "M": 24, "N": 25, "O": 26, "P": 27, "Q": 28, "R": 29,
    "S": 30, "T": 31, "U": 32, "V": 34, "W": 35, "X": 36, "Y": 37, "Z": 38,
}


@dataclass
class ContainerIdMatch:
    raw: str
    normalized_10: str
    check_digit: Optional[int]
    expected_check_digit: int
    is_valid: bool


@dataclass
class LineItem:
    description: str
    amount: float


@dataclass
class ParsedDocument:
    container_ids: List[ContainerIdMatch] = field(default_factory=list)
    primary_container_id: Optional[str] = None
    iso6346_valid: Optional[bool] = None
    dates: List[str] = field(default_factory=list)
    line_items: List[LineItem] = field(default_factory=list)
    line_items_sum: float = 0.0
    declared_total: Optional[float] = None
    total_matches_items: Optional[bool] = None
    doc_type: str = "unknown"

    @property
    def has_valid_container(self) -> bool:
        return bool(self.iso6346_valid)


def compute_iso6346_check_digit(code_10: str) -> int:
    cleaned = code_10.strip().upper()
    if len(cleaned) != 10 or not re.fullmatch(r"[A-Z]{3}[UJZ]\d{6}", cleaned):
        raise ValueError(f"Invalid 10-char ISO 6346 prefix/serial: {code_10!r}")

    total = 0
    for idx, ch in enumerate(cleaned):
        val = LETTER_VALUES[ch] if ch.isalpha() else int(ch)
        weight = 1 << idx
        total += val * weight

    remainder = total % 11
    return 0 if remainder == 10 else remainder


def _parse_amount(raw: str) -> Optional[float]:
    try:
        return float(raw.replace(",", "").strip())
    except ValueError:
        return None


def _classify_doc_type(upper_text: str) -> str:
    if "ESTIMATE" in upper_text or "REPAIR" in upper_text or "WORK ORDER" in upper_text:
        return "repair_estimate"
    if "GATE-IN" in upper_text or "GATE IN" in upper_text or "GATE-OUT" in upper_text or "EIR" in upper_text:
        return "gate_receipt"
    if "INVOICE" in upper_text or "TOTAL" in upper_text:
        return "invoice"
    if "INSPECTION" in upper_text or "SURVEY" in upper_text:
        return "inspection_sheet"
    return "unknown"


def parse_document_text(text: str, total_tolerance_abs: float = 0.05) -> ParsedDocument:
    upper = text.upper()
    doc = ParsedDocument(doc_type=_classify_doc_type(upper))

    # 1. ISO 6346 container IDs
    seen_codes = set()
    for match in ISO6346_RE.finditer(upper):
        code_10 = match.group(1)
        cd_str = match.group(2)
        if code_10 in seen_codes:
            continue
        seen_codes.add(code_10)
        expected = compute_iso6346_check_digit(code_10)
        actual = int(cd_str) if cd_str else None
        is_valid = (actual is not None) and (actual == expected)
        raw = f"{code_10}{cd_str}"
        doc.container_ids.append(
            ContainerIdMatch(
                raw=raw,
                normalized_10=code_10,
                check_digit=actual,
                expected_check_digit=expected,
                is_valid=is_valid,
            )
        )

    if doc.container_ids:
        preferred = next((m for m in doc.container_ids if m.is_valid), doc.container_ids[0])
        doc.primary_container_id = preferred.raw
        doc.iso6346_valid = preferred.is_valid

    # 2. Dates
    seen_dates = set()
    for pattern in DATE_RES:
        for m in pattern.finditer(text):
            val = m.group(1).strip()
            if val not in seen_dates:
                seen_dates.add(val)
                doc.dates.append(val)

    # 3. Line items & totals
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    total_candidates: List[float] = []

    for line in lines:
        line_upper = line.upper()
        is_total_line = any(k in line_upper for k in ("GRAND TOTAL", "TOTAL DUE", "TOTAL AMOUNT", "TOTAL:", "BALANCE DUE"))
        if is_total_line:
            nums = [_parse_amount(m.group(1)) for m in CURRENCY_NUM_RE.finditer(line)]
            valid_nums = [n for n in nums if n is not None]
            if valid_nums:
                total_candidates.append(valid_nums[-1])
            continue

        if any(k in line_upper for k in ("SUBTOTAL", "TAX", "GST", "VAT")):
            continue

        item_match = LINE_ITEM_RE.match(line)
        if item_match:
            desc = re.sub(r"\s+", " ", item_match.group(1)).strip(" :-")
            amt = _parse_amount(item_match.group(2))
            if amt is not None and len(desc) >= 3:
                doc.line_items.append(LineItem(description=desc, amount=amt))

    if not total_candidates:
        # Fallback: look for a standalone TOTAL token followed by currency on next/same text
        fallback_total = re.search(
            r"\bTOTAL\b[^0-9\n]{0,12}([0-9]{1,3}(?:,[0-9]{3})*\.[0-9]{2}|[0-9]+\.[0-9]{2})",
            upper,
        )
        if fallback_total:
            val = _parse_amount(fallback_total.group(1))
            if val is not None:
                total_candidates.append(val)

    doc.line_items_sum = round(sum(item.amount for item in doc.line_items), 2)
    if total_candidates:
        doc.declared_total = round(total_candidates[-1], 2)
        if doc.line_items:
            doc.total_matches_items = abs(doc.declared_total - doc.line_items_sum) <= total_tolerance_abs

    return doc