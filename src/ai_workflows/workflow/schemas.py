"""Output contracts. The model must produce data that matches these, or it is rejected."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class Classification(BaseModel):
    category: Literal["invoice", "receipt", "contract", "other"]
    confidence: float = Field(ge=0.0, le=1.0)


class LineItem(BaseModel):
    description: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None


class Invoice(BaseModel):
    invoice_number: str | None = None
    vendor_name: str | None = None
    issue_date: date | None = None
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    line_items: list[LineItem] = Field(default_factory=list)


STATUSES = ("processed", "needs_review", "unsupported")
