"""Invoice workflow: classification routing, arithmetic checks, retry and human review."""

import json
from pathlib import Path

from ai_workflows.llm import Router
from ai_workflows.workflow import Invoice, process_document
from ai_workflows.workflow.steps import check_invoice

from .conftest import FakeLLM, ROOT

INVOICE_TEXT = (ROOT / "data" / "sample_inputs" / "invoice_001.txt").read_text(encoding="utf-8")

GOOD_INVOICE = {
    "invoice_number": "INV-2026-0142",
    "vendor_name": "Nimbus Partner Supplies S.A.C.",
    "issue_date": "2026-03-14",
    "currency": "USD",
    "subtotal": 1180.0,
    "tax": 212.4,
    "total": 1392.4,
    "line_items": [
        {"description": "Cloud hosting", "quantity": 2, "unit_price": 300.0, "amount": 600.0},
        {"description": "Support plan", "quantity": 1, "unit_price": 200.0, "amount": 200.0},
        {"description": "Data migration", "quantity": 4, "unit_price": 95.0, "amount": 380.0},
    ],
}
CLASSIFY_INVOICE = json.dumps({"category": "invoice", "confidence": 0.97})


def _invoice(**overrides) -> str:
    data = json.loads(json.dumps(GOOD_INVOICE))
    data.update(overrides)
    return json.dumps(data)


# ---------- deterministic checks ----------

def test_correct_invoice_has_no_issues():
    assert check_invoice(Invoice(**GOOD_INVOICE)) == []


def test_wrong_total_is_detected():
    inv = Invoice(**{**GOOD_INVOICE, "total": 1400.0})
    assert "total!=subtotal+tax" in check_invoice(inv)


def test_wrong_line_amount_is_detected():
    inv = Invoice(**GOOD_INVOICE)
    inv.line_items[0].amount = 999.0
    issues = check_invoice(inv)
    assert "line0:quantity*price!=amount" in issues
    assert "subtotal!=sum(lines)" in issues


def test_missing_fields_are_reported():
    issues = check_invoice(Invoice(total=10.0))
    assert "missing:invoice_number" in issues and "missing:line_items" in issues


# ---------- pipeline ----------

def test_clean_invoice_is_processed():
    fake = FakeLLM(replies=[CLASSIFY_INVOICE, _invoice()])
    result = process_document(INVOICE_TEXT, Router([fake]))
    assert result.status == "processed"
    assert result.issues == []
    assert result.data["total"] == 1392.4
    assert len(fake.calls) == 2  # classify + extract


def test_wrong_extraction_is_corrected_by_retry():
    wrong = _invoice(total=1500.0)
    fake = FakeLLM(replies=[CLASSIFY_INVOICE, wrong, _invoice()])
    result = process_document(INVOICE_TEXT, Router([fake]))
    assert result.status == "processed"
    assert any("extract:retry1" in t for t in result.trace)
    # The retry prompt must say which checks failed.
    assert "total!=subtotal+tax" in fake.calls[2][1]


def test_still_wrong_after_retry_goes_to_review():
    wrong = _invoice(total=1500.0)
    fake = FakeLLM(replies=[CLASSIFY_INVOICE, wrong, wrong])
    result = process_document(INVOICE_TEXT, Router([fake]))
    assert result.status == "needs_review"
    assert "total!=subtotal+tax" in result.issues


def test_non_invoice_is_unsupported():
    fake = FakeLLM(replies=[json.dumps({"category": "contract", "confidence": 0.9})])
    result = process_document(INVOICE_TEXT, Router([fake]))
    assert result.status == "unsupported"
    assert len(fake.calls) == 1


def test_low_confidence_classification_goes_to_review():
    fake = FakeLLM(replies=[json.dumps({"category": "invoice", "confidence": 0.5}), _invoice()])
    result = process_document(INVOICE_TEXT, Router([fake]))
    assert result.status == "needs_review"
    assert any(i.startswith("low_confidence") for i in result.issues)


def test_injected_document_is_never_sent_to_the_model():
    injected = (ROOT / "data" / "sample_inputs" / "invoice_002_injection.txt").read_text(encoding="utf-8")
    fake = FakeLLM(replies=[CLASSIFY_INVOICE, _invoice()])
    result = process_document(injected, Router([fake]))
    assert result.status == "needs_review"
    assert "possible_prompt_injection" in result.issues
    assert fake.calls == []


def test_non_json_model_output_goes_to_review():
    fake = FakeLLM(replies=[CLASSIFY_INVOICE, "Sure! The total is 1392.40."])
    result = process_document(INVOICE_TEXT, Router([fake]))
    assert result.status == "needs_review"
    assert result.issues[0].startswith("parse_error")


def test_all_providers_down_goes_to_review_not_a_crash():
    fake = FakeLLM(fail=True)
    result = process_document(INVOICE_TEXT, Router([fake]))
    assert result.status == "needs_review"
    assert result.issues == ["llm_unavailable"]


def test_oversized_document_is_rejected():
    fake = FakeLLM(replies=[])
    result = process_document("x" * 30000, Router([fake]), max_chars=20000)
    assert result.status == "needs_review"
    assert fake.calls == []
