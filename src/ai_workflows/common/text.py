"""Shared text helpers: tokenizing and stopwords."""

from __future__ import annotations

import re

_WORD = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS = frozenset(
    """a an the and or of to in on for with is are was were be been it this that
    by as at from can do does i you your we our my me not no if so than then there
    their they them what which who how when where why will would should could""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens (unicode-aware, so accented letters are kept)."""
    return _WORD.findall(text.lower())


def content_words(text: str, min_len: int = 3) -> list[str]:
    """Tokens that carry meaning: no stopwords, no very short words."""
    return [w for w in tokenize(text) if w not in STOPWORDS and len(w) >= min_len]
