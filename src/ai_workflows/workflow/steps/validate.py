"""Step 3: deterministic business checks. No LLM here: arithmetic is verified by code.

A model can misread a total; code cannot. Every failed check is a reason for review.
"""

from __future__ import annotations

from ..schemas import Invoice

REQUIRED = ("invoice_number", "vendor_name", "issue_date", "currency", "subtotal", "tax", "total")


def check_invoice(inv: Invoice, tol: float = 0.01) -> list[str]:
    issues: list[str] = []

    for field_name in REQUIRED:
        if getattr(inv, field_name) in (None, ""):
            issues.append(f"missing:{field_name}")
    if not inv.line_items:
        issues.append("missing:line_items")

    for i, line in enumerate(inv.line_items):
        if None in (line.quantity, line.unit_price, line.amount):
            issues.append(f"line{i}:incomplete")
        elif abs(line.quantity * line.unit_price - line.amount) > tol:
            issues.append(f"line{i}:quantity*price!=amount")

    amounts = [line.amount for line in inv.line_items if line.amount is not None]
    if inv.subtotal is not None and amounts and abs(sum(amounts) - inv.subtotal) > tol:
        issues.append("subtotal!=sum(lines)")
    if None not in (inv.subtotal, inv.tax, inv.total):
        if abs(inv.subtotal + inv.tax - inv.total) > tol:
            issues.append("total!=subtotal+tax")
    return issues
