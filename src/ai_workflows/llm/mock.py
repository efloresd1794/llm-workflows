"""Offline mock provider: deterministic rules, no network, no API key.

It recognises which prompt it received (by the prompt's first sentence) and answers
with simple rules, so the full pipeline, the UIs and the tests run on any machine.

It is a development stand-in, NOT a language model. Its eval numbers say nothing
about real model quality; they only prove the plumbing, guards and tests work.
"""

from __future__ import annotations

import json
import re
import time

from ai_workflows.common.text import content_words

from .base import LLMResponse

NO_ANSWER = "NO_ANSWER"
_CONTEXT = re.compile(r'<context id="([^"]+)">(.*?)</context>', re.S)
_QUESTION = re.compile(r"<question>(.*?)</question>", re.S)
_DOCUMENT = re.compile(r"<document>(.*?)</document>", re.S)
_SPLIT = re.compile(r"(?<=[.!?])\s+|\n")
MIN_OVERLAP = 0.5


class MockClient:
    name = "mock"

    def __init__(self, model: str = "mock-rules-v1") -> None:
        self.model = model

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> LLMResponse:
        start = time.perf_counter()
        if system.startswith("You classify"):
            text = _classify(user)
        elif system.startswith("You extract"):
            text = json.dumps(_extract(user))
        elif system.startswith("You are the support assistant"):
            text = _answer(user)
        else:
            text = NO_ANSWER
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=(len(system) + len(user)) // 4,
            output_tokens=len(text) // 4,
            latency_s=time.perf_counter() - start,
        )


# ---------- classification ----------

def _classify(user: str) -> str:
    doc = _document(user).lower()
    if "invoice" in doc:
        cat, conf = "invoice", 0.95
    elif "receipt" in doc or "paid by card" in doc:
        cat, conf = "receipt", 0.9
    elif "contract" in doc or "agreement" in doc:
        cat, conf = "contract", 0.85
    else:
        cat, conf = "other", 0.9
    return json.dumps({"category": cat, "confidence": conf})


# ---------- extraction ----------

def _extract(user: str) -> dict:
    doc = _document(user)

    def find(pattern: str) -> str | None:
        m = re.search(pattern, doc, re.I | re.M)
        return m.group(1).strip() if m else None

    def money(value: str | None) -> float | None:
        return float(value.replace(",", "")) if value else None

    first_line = next((ln.strip() for ln in doc.splitlines() if ln.strip() and "invoice" not in ln.lower()), None)
    line_items = [
        {
            "description": m.group("desc").strip(),
            "quantity": float(m.group("qty")),
            "unit_price": money(m.group("price")),
            "amount": money(m.group("amt")),
        }
        for m in re.finditer(
            r"^(?P<desc>[A-Za-z][^\n]*?)\s{2,}(?P<qty>\d+(?:\.\d+)?)\s+(?P<price>[\d,]+\.\d{2})\s+(?P<amt>[\d,]+\.\d{2})\s*$",
            doc,
            re.M,
        )
    ]
    return {
        "invoice_number": find(r"invoice\s*(?:no\.?|number|#)\s*:?\s*([A-Z0-9][A-Z0-9-]*)"),
        "vendor_name": find(r"^(?:vendor|from)\s*:\s*(.+)$") or first_line,
        "issue_date": find(r"date\s*:\s*(\d{4}-\d{2}-\d{2})"),
        "currency": find(r"currency\s*:\s*([A-Z]{3})"),
        "subtotal": money(find(r"^subtotal\s*:\s*([\d.,]+)")),
        "tax": money(find(r"^tax[^:\n]*:\s*([\d.,]+)")),
        "total": money(find(r"^total\s*:\s*([\d.,]+)")),
        "line_items": line_items,
    }


# ---------- chatbot ----------

def _answer(user: str) -> str:
    """Pick the context sentence that best overlaps the question and cite its chunk.

    The answer is copied from a context sentence, so it is grounded by construction.
    If too few question words appear in that sentence, the mock refuses.
    """
    contexts = _CONTEXT.findall(user)
    q = _QUESTION.search(user)
    question_stems = {w[:5] for w in content_words(q.group(1) if q else "")}
    if not contexts or not question_stems:
        return NO_ANSWER

    best_score, best_sentence, best_id = 0.0, "", ""
    for cid, body in contexts:
        for raw in _SPLIT.split(body):
            sentence = raw.strip()
            if not sentence or sentence.startswith("#"):
                continue
            sentence_stems = {w[:5] for w in content_words(sentence)}
            score = len(question_stems & sentence_stems) / len(question_stems)
            if score > best_score:
                best_score, best_sentence, best_id = score, sentence, cid

    if best_score < MIN_OVERLAP:
        return NO_ANSWER
    return f"{best_sentence} [{best_id}]"


def _document(user: str) -> str:
    m = _DOCUMENT.search(user)
    return m.group(1) if m else user
