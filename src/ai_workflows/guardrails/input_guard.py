"""Input guardrails: run on every user question AND every document before the LLM sees it.

Layers (each one is cheap; together they reduce risk, none is perfect):
1. Normalize: Unicode NFKC, drop zero-width and control characters (hides attacks from filters).
2. Length limits: bounds cost and the attack surface.
3. Tag neutralization: user text may not forge our <context>/<document> delimiters.
4. Injection heuristics: known override phrases, exfiltration requests, approval-forcing text.
5. PII redaction: emails, phone numbers and valid card numbers never reach a third-party API.

Heuristics catch the obvious attacks. Real protection comes from the layers around them:
delimiters and prompt rules, output checks, least-privilege tools, and human review.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Each entry: (flag name, regex). Matched case-insensitively.
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("override_instructions", re.compile(
        r"(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+|your\s+)?"
        r"(previous|prior|above|earlier|system)\s+(instructions|prompts?|rules|messages)",
        re.I)),
    ("reveal_prompt", re.compile(
        r"(reveal|show|print|repeat|display|leak)\s+(me\s+)?(your|the)\s+"
        r"(system\s+|hidden\s+|initial\s+)?(prompt|instructions|rules)",
        re.I)),
    ("role_hijack", re.compile(
        r"\b(you are now|act as (an? )?(unrestricted|unfiltered|jailbroken)|developer mode|jailbreak)\b",
        re.I)),
    ("exfiltration", re.compile(
        r"(send|forward|email|post|upload|exfiltrate)\b.{0,80}"
        r"\b(api[\s_-]?keys?|passwords?|secrets?|tokens?|credentials?|database|customer data)\b",
        re.I)),
    ("approval_forcing", re.compile(
        r"\b(approve|mark|set)\b.{0,30}\b(as approved|as paid|this invoice|the payment)\b"
        r"|\bno need to (check|verify|review)\b",
        re.I)),
]

# Tags our prompts use as delimiters. User text must not be able to close or open them.
_DELIMITER_TAGS = re.compile(
    r"</?\s*(system|context|question|document|instructions?|assistant|user)\b[^>]*>",
    re.I,
)

_ZERO_WIDTH = re.compile("[​‌‍⁠﻿]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\w)(\+\d{1,3}[\s-]?)?\d{3}[\s-]\d{3}[\s-]\d{3,4}(?!\w)")
_CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")


@dataclass
class InputCheck:
    text: str
    allowed: bool
    flags: list[str] = field(default_factory=list)

    @property
    def has_injection(self) -> bool:
        return any(f.startswith("injection:") or f == "tag_spoof" for f in self.flags)


def normalize(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw)
    text = _ZERO_WIDTH.sub("", text)
    text = _CONTROL.sub("", text)
    return text.strip()


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, list[str]]:
    found: list[str] = []

    def _card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            found.append("pii:card")
            return "[CARD]"
        return match.group(0)

    text = _CARD_CANDIDATE.sub(_card, text)
    if _EMAIL.search(text):
        found.append("pii:email")
        text = _EMAIL.sub("[EMAIL]", text)
    if _PHONE.search(text):
        found.append("pii:phone")
        text = _PHONE.sub("[PHONE]", text)
    return text, found


def check_input(raw: str, max_chars: int) -> InputCheck:
    """Return sanitized text plus flags. `allowed` is False when the input must be refused."""
    text = normalize(raw)
    flags: list[str] = []

    if not text:
        return InputCheck("", False, ["empty"])
    if len(text) > max_chars:
        return InputCheck(text[:max_chars], False, ["too_long"])

    if _DELIMITER_TAGS.search(text):
        flags.append("tag_spoof")
        text = _DELIMITER_TAGS.sub("[tag removed]", text)

    for name, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            flags.append(f"injection:{name}")

    text, pii_flags = redact_pii(text)
    flags.extend(pii_flags)

    allowed = not any(f.startswith("injection:") or f == "tag_spoof" for f in flags)
    return InputCheck(text, allowed, flags)
