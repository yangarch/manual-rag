import re
from dataclasses import dataclass

# Headings such as "제2장: 휴가 규정" (chapter) and "2.1 연차 휴가" (section).
_CHAPTER_RE = re.compile(r"^제\s*\d+\s*장")
_SECTION_RE = re.compile(r"^\d+\.\d+(\.\d+)?")


@dataclass
class Chunk:
    text: str
    section: str  # e.g. "제2장 휴가 규정 > 2.1 연차 휴가" ("" if no heading)


def _split_units(text: str) -> list[str]:
    """Break text into line-level units, dropping blanks. Packing these back
    together keeps logical lines intact rather than cutting mid-sentence."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def _hard_split(unit: str, chunk_size: int) -> list[str]:
    return [unit[i : i + chunk_size] for i in range(0, len(unit), chunk_size)]


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks bounded by chunk_size characters.

    Lines are packed greedily up to chunk_size; when a chunk closes, the tail
    `overlap` characters carry into the next one to preserve context across the
    boundary. Lines longer than chunk_size are hard-split first.
    """
    text = text.strip()
    if not text:
        return []
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    pieces: list[str] = []
    for unit in _split_units(text):
        pieces.extend(_hard_split(unit, chunk_size) if len(unit) > chunk_size else [unit])

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = piece if not current else f"{current}\n{piece}"
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        tail = current[-overlap:] if overlap else ""
        current = f"{tail}\n{piece}".strip() if tail else piece

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _normalize_heading(line: str) -> str:
    return line.rstrip(":：").strip()


def _parse_sections(text: str) -> list[tuple[str, str]]:
    """Group lines into (section_label, body) by chapter/section headings.

    The label combines the current chapter and section (e.g.
    "제2장 휴가 규정 > 2.1 연차 휴가"). Heading lines are kept as the label only
    (not in the body), so a heading with no content yields no chunk. Text before
    any heading gets an empty label.
    """
    chapter = ""
    label = ""
    lines: list[str] = []
    sections: list[tuple[str, str]] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _CHAPTER_RE.match(line):
            if lines:
                sections.append((label, "\n".join(lines)))
                lines = []
            chapter = _normalize_heading(line)
            label = chapter
        elif _SECTION_RE.match(line):
            if lines:
                sections.append((label, "\n".join(lines)))
                lines = []
            section = _normalize_heading(line)
            label = f"{chapter} > {section}" if chapter else section
        else:
            lines.append(line)

    if lines:
        sections.append((label, "\n".join(lines)))
    return sections


def chunk_document(text: str, chunk_size: int, overlap: int) -> list[Chunk]:
    """Structure-aware chunking: split by logical sections first, then pack each
    section's body into size-bounded chunks while keeping its heading label."""
    chunks: list[Chunk] = []
    for label, body in _parse_sections(text):
        for piece in chunk_text(body, chunk_size, overlap):
            chunks.append(Chunk(text=piece, section=label))
    return chunks
