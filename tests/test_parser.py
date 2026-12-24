from src.parser import compute_iso6346_check_digit, parse_document_text


def test_iso6346_check_digit_known_examples():
    # Canonical ISO 6346 example: CSQU3054383 -> check digit 3
    assert compute_iso6346_check_digit("CSQU305438") == 3
    cd = compute_iso6346_check_digit("MSCU907032")
    assert 0 <= cd <= 9


def test_parse_repair_estimate_valid_and_reconciled():
    cd = compute_iso6346_check_digit("MSCU907032")
    container_id = f"MSCU907032{cd}"
    sample = f"""
    EOS DEPOT REPAIR ESTIMATE
    Date: 2026-12-24
    Container: {container_id}
    CORRUGATED PANEL PATCH     220.00
    DOOR GASKET REPLACE        180.50
    SUBTOTAL                   400.50
    GRAND TOTAL                $400.50
    """
    parsed = parse_document_text(sample)
    assert parsed.doc_type == "repair_estimate"
    assert parsed.primary_container_id == container_id
    assert parsed.iso6346_valid is True
    assert parsed.dates == ["2026-12-24"]
    assert parsed.line_items_sum == 400.50
    assert parsed.declared_total == 400.50
    assert parsed.total_matches_items is True


def test_parse_detects_bad_check_digit_and_total_mismatch():
    cd = compute_iso6346_check_digit("MSCU907032")
    wrong_cd = (cd + 1) % 10
    sample = f"""
    GATE-IN RECEIPT
    Container: MSCU907032{wrong_cd}
    PANEL WELDING              300.00
    TOTAL DUE                  $500.00
    """
    parsed = parse_document_text(sample)
    assert parsed.primary_container_id == f"MSCU907032{wrong_cd}"
    assert parsed.iso6346_valid is False
    assert parsed.total_matches_items is False