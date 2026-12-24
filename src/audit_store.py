from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS document_triage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT UNIQUE NOT NULL,
    source_path TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    container_id TEXT,
    iso6346_valid INTEGER,
    dates_json TEXT NOT NULL,
    line_items_count INTEGER NOT NULL,
    line_items_sum REAL NOT NULL,
    declared_total REAL,
    total_matches_items INTEGER,
    ocr_confidence REAL NOT NULL,
    blur_score REAL NOT NULL,
    brightness_mean REAL NOT NULL,
    glare_ratio REAL NOT NULL,
    elapsed_ms REAL NOT NULL,
    triage_status TEXT NOT NULL,
    triage_reasons TEXT NOT NULL,
    reviewer_status TEXT NOT NULL DEFAULT 'PENDING',
    reviewer_notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
"""


@dataclass
class AuditRecord:
    doc_id: str
    source_path: str
    doc_type: str
    container_id: Optional[str]
    iso6346_valid: Optional[bool]
    dates: List[str]
    line_items_count: int
    line_items_sum: float
    declared_total: Optional[float]
    total_matches_items: Optional[bool]
    ocr_confidence: float
    blur_score: float
    brightness_mean: float
    glare_ratio: float
    elapsed_ms: float
    triage_status: str
    triage_reasons: List[str]


class AuditStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def upsert_record(self, rec: AuditRecord) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO document_triage (
                    doc_id, source_path, doc_type, container_id, iso6346_valid,
                    dates_json, line_items_count, line_items_sum, declared_total,
                    total_matches_items, ocr_confidence, blur_score, brightness_mean,
                    glare_ratio, elapsed_ms, triage_status, triage_reasons, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source_path=excluded.source_path,
                    doc_type=excluded.doc_type,
                    container_id=excluded.container_id,
                    iso6346_valid=excluded.iso6346_valid,
                    dates_json=excluded.dates_json,
                    line_items_count=excluded.line_items_count,
                    line_items_sum=excluded.line_items_sum,
                    declared_total=excluded.declared_total,
                    total_matches_items=excluded.total_matches_items,
                    ocr_confidence=excluded.ocr_confidence,
                    blur_score=excluded.blur_score,
                    brightness_mean=excluded.brightness_mean,
                    glare_ratio=excluded.glare_ratio,
                    elapsed_ms=excluded.elapsed_ms,
                    triage_status=excluded.triage_status,
                    triage_reasons=excluded.triage_reasons,
                    updated_at=excluded.updated_at
                """,
                (
                    rec.doc_id,
                    rec.source_path,
                    rec.doc_type,
                    rec.container_id,
                    None if rec.iso6346_valid is None else int(rec.iso6346_valid),
                    json.dumps(rec.dates),
                    rec.line_items_count,
                    rec.line_items_sum,
                    rec.declared_total,
                    None if rec.total_matches_items is None else int(rec.total_matches_items),
                    rec.ocr_confidence,
                    rec.blur_score,
                    rec.brightness_mean,
                    rec.glare_ratio,
                    rec.elapsed_ms,
                    rec.triage_status,
                    "; ".join(rec.triage_reasons),
                    now,
                ),
            )

    def override_review(self, doc_id: str, reviewer_status: str, notes: str = "") -> bool:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE document_triage
                SET reviewer_status = ?, reviewer_notes = ?, updated_at = ?
                WHERE doc_id = ?
                """,
                (reviewer_status.upper(), notes, now, doc_id),
            )
            return cur.rowcount > 0

    def fetch_all(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM document_triage ORDER BY id ASC").fetchall()
            return [dict(r) for r in rows]

    def export_csv_and_html(self, csv_path: Path, html_path: Path) -> None:
        rows = self.fetch_all()
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "doc_id", "source_path", "doc_type", "container_id", "iso6346_valid",
            "line_items_sum", "declared_total", "total_matches_items",
            "ocr_confidence", "blur_score", "elapsed_ms",
            "triage_status", "triage_reasons", "reviewer_status", "reviewer_notes",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in rows:
                writer.writerow(r)

        tr_html = []
        for r in rows:
            badge_color = {
                "AUTO_ACCEPT": "#1f7a4c",
                "HUMAN_REVIEW": "#b26a00",
                "FAILED_SCAN": "#a61c1c",
            }.get(r["triage_status"], "#444")
            declared_total_str = "" if r["declared_total"] is None else f"{r['declared_total']:.2f}"
            tr_html.append(
                "<tr>"
                f"<td>{html.escape(str(r['doc_id']))}</td>"
                f"<td>{html.escape(str(r['doc_type']))}</td>"
                f"<td>{html.escape(str(r['container_id'] or '-'))}</td>"
                f"<td>{html.escape(str(r['iso6346_valid']))}</td>"
                f"<td>{r['line_items_sum']:.2f}</td>"
                f"<td>{html.escape(declared_total_str)}</td>"
                f"<td>{r['ocr_confidence']:.1f}</td>"
                f"<td>{r['elapsed_ms']:.1f}</td>"
                f"<td><span style='color:#fff;background:{badge_color};padding:2px 6px;border-radius:4px;'>{html.escape(str(r['triage_status']))}</span></td>"
                f"<td>{html.escape(str(r['triage_reasons']))}</td>"
                f"<td>{html.escape(str(r['reviewer_status']))}</td>"
                f"<td>{html.escape(str(r['reviewer_notes']))}</td>"
                "</tr>"
            )

        body_rows = "".join(tr_html)
        page_html = (
            "<!doctype html>\n"
            '<html lang="en">\n'
            "<head>\n"
            '  <meta charset="utf-8">\n'
            "  <title>Container Document OCR Triage Report</title>\n"
            "  <style>\n"
            "    body { font-family: Arial, sans-serif; margin: 24px; color: #1b1f23; }\n"
            "    table { border-collapse: collapse; width: 100%; font-size: 13px; }\n"
            "    th, td { border: 1px solid #d0d7de; padding: 8px; text-align: left; }\n"
            "    th { background: #f6f8fa; }\n"
            "  </style>\n"
            "</head>\n"
            "<body>\n"
            "  <h1>Container Document &amp; Repair-Estimate OCR Triage Report</h1>\n"
            f"  <p>Total records: {len(rows)}</p>\n"
            "  <table>\n"
            "    <thead>\n"
            "      <tr>\n"
            "        <th>Doc ID</th><th>Type</th><th>Container ID</th><th>ISO Valid</th>\n"
            "        <th>Items Sum</th><th>Declared Total</th><th>OCR Conf</th><th>Latency (ms)</th>\n"
            "        <th>Triage</th><th>Reasons</th><th>Reviewer</th><th>Notes</th>\n"
            "      </tr>\n"
            "    </thead>\n"
            f"    <tbody>{body_rows}</tbody>\n"
            "  </table>\n"
            "</body>\n"
            "</html>\n"
        )
        html_path.write_text(page_html, encoding="utf-8")