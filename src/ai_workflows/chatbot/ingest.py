"""Loads Markdown documents and splits them into citable chunks by '## ' section.

Each chunk gets an id like "refund-policy-02": the citation the model must use.
Chunks pass through the same input normalization as user text, because documents
are also untrusted data (indirect prompt injection can hide in them).
"""

from __future__ import annotations

from pathlib import Path

from ai_workflows.guardrails.input_guard import normalize

from .retriever import Chunk


def load_chunks(doc_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(doc_dir.glob("*.md")):
        if path.name.startswith("."):  # skip macOS "._" metadata files
            continue
        sections = _split_sections(path.read_text(encoding="utf-8"))
        for i, body in enumerate(sections, start=1):
            if not body.strip():
                continue
            chunks.append(Chunk(id=f"{path.stem}-{i:02d}", doc=path.stem, text=normalize(body)))
    return chunks


def _split_sections(markdown: str) -> list[str]:
    """Split on '## ' headings. A document title (or any text before the first
    heading) is kept with the first section, so ids start at -01 on real content."""
    sections: list[str] = []
    current: list[str] = []
    seen_heading = False
    for line in markdown.splitlines():
        if line.startswith("## "):
            if seen_heading and current:
                sections.append("\n".join(current))
                current = []
            seen_heading = True
        current.append(line)
    if current:
        sections.append("\n".join(current))
    return sections
