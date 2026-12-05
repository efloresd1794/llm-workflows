"""Prompts live as versioned Markdown files (e.g. chatbot_answer_v1.md).

Keeping prompts out of code makes them reviewable, diffable and evaluable:
a new version is a new file, and the evals show whether it is better.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    path = PROMPT_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path.read_text(encoding="utf-8").strip()
