from __future__ import annotations

import argparse
from pathlib import Path
import yaml
from src.audit_store import AuditStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Human-in-the-loop review CLI for container OCR triage.")
    parser.add_argument("--config", default="configs/triage.yaml")
    parser.add_argument("--list", action="store_true", help="List all records needing review or pending sign-off.")
    parser.add_argument("--doc-id", help="Document ID to override.")
    parser.add_argument("--status", choices=["APPROVED", "REJECTED", "ESCALATED"], help="Reviewer override status.")
    parser.add_argument("--notes", default="", help="Optional reviewer note.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    store = AuditStore(Path(cfg["paths"]["db_path"]))

    if args.doc_id and args.status:
        ok = store.override_review(args.doc_id, args.status, args.notes)
        if not ok:
            raise SystemExit(f"doc_id not found: {args.doc_id}")
        store.export_csv_and_html(Path(cfg["paths"]["csv_path"]), Path(cfg["paths"]["html_path"]))
        print(f"Updated {args.doc_id} -> {args.status}")
        return

    rows = store.fetch_all()
    if args.list or not (args.doc_id or args.status):
        for r in rows:
            print(
                f"{r['doc_id']} | triage={r['triage_status']} | review={r['reviewer_status']} | "
                f"container={r['container_id']} | total={r['declared_total']} | reasons={r['triage_reasons']}"
            )


if __name__ == "__main__":
    main()