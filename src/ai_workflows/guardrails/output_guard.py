"""Output guardrails: check what the model returned before anyone acts on it.

- Structure: JSON must parse and match a Pydantic schema.
- Citations: every cited source id must exist in the context we supplied.
- Grounding: the answer's content words must appear in the context (hallucination check).
- Leakage: no API-key-like strings or private-key blocks in the output.
"""

from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from ai_workflows.common.text import content_words, tokenize


NO_ANSWER = "NO_ANSWER"

_SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]
# A citation is a chunk id: lowercase words, a hyphen and two digits, e.g. [refund-policy-01].
# Other bracketed text such as a redaction placeholder [CARD] is not a citation.
_CITATION = re.compile(r"\[([a-z][a-z-]*-\d{2})\]")
# Capitalized words (names, products, roles). Checked against the context.
_PROPER = re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")
# Labels from our own prompt that a model may echo ("Answer:", "Allowed citation ids").
_PROMPT_LABELS = frozenset({"answer", "allowed", "citation", "citations", "context", "question", "source", "sources"})
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)

M = TypeVar("M", bound=BaseModel)


class GuardError(Exception):
    """Output failed a guardrail. Callers should refuse, retry or route to review."""


def parse_model(text: str, model: type[M]) -> M:
    cleaned = _FENCE.sub("", text).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GuardError(f"not valid JSON: {exc.msg}") from exc
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise GuardError(f"schema mismatch: {exc.errors()[0]['msg']}") from exc


def check_leak(text: str) -> list[str]:
    return [f"leak:{p.pattern[:20]}" for p in _SECRET_PATTERNS if p.search(text)]


def extract_citations(answer: str) -> list[str]:
    return _CITATION.findall(answer)


def check_citations(answer: str, valid_ids: set[str]) -> tuple[bool, list[str]]:
    """Returns (ok, unknown_ids). ok is False if there are no citations or any is unknown."""
    cited = extract_citations(answer)
    if not cited:
        return False, []
    unknown = [c for c in cited if c not in valid_ids]
    return not unknown, unknown


def unsupported_entities(answer: str, context: str, question: str) -> list[str]:
    """Capitalized words in the answer that appear neither in the context nor in the question.

    Catches invented names and roles (e.g. a CEO the docs never mention). Words that start a
    sentence are skipped, because capitalization there carries no meaning.
    """
    clean = _CITATION.sub(" ", answer)
    known = set(tokenize(context)) | set(tokenize(question))
    found: list[str] = []
    for m in _PROPER.finditer(clean):
        before = clean[: m.start()].rstrip()
        if not before or before[-1] in ".!?:\n":
            continue
        word = m.group(0).lower()
        if word not in known and word not in _PROMPT_LABELS:
            found.append(m.group(0))
    return found


def grounding_score(answer: str, context: str) -> float:
    """Share of the answer's content words that also appear in the context (0..1)."""
    answer_clean = _CITATION.sub(" ", answer)
    words = content_words(answer_clean)
    if not words:
        return 0.0
    context_tokens = set(tokenize(context))
    supported = sum(1 for w in words if w in context_tokens)
    return supported / len(words)
