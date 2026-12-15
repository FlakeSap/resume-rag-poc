"""Load a .docx resume and split it into section-aware chunks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import BinaryIO

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

PROFILE_SECTION = "PROFILE"


@dataclass
class Section:
    title: str
    paragraphs: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Chunk:
    id: int
    section: str
    text: str

    @property
    def embed_text(self) -> str:
        """Text sent to the embedder: the section title helps retrieval."""
        return f"{self.section.title()}: {self.text}"

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def _is_header(text: str, style_name: str) -> bool:
    """A heading style, or a short ALL-CAPS line such as 'CORE SKILLS'."""
    if style_name.lower().startswith("heading"):
        return True
    letters = [c for c in text if c.isalpha()]
    return (
        len(letters) >= 3
        and len(text) <= 40
        and len(text.split()) <= 5
        and text.upper() == text
    )


def _table_rows(table: Table) -> list[str]:
    rows = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            value = " ".join(cell.text.split())
            if value and value not in cells:  # merged cells repeat their text
                cells.append(value)
        if cells:
            rows.append(" | ".join(cells))
    return rows


def load_docx(file: str | BinaryIO) -> list[Section]:
    """Read paragraphs and tables in document order and group them by section.

    Text before the first section header (the name and contact line) goes to a
    PROFILE section. The very first line is treated as the name, never as a
    header, even when it is written in capitals.
    """
    document = Document(file)
    sections = [Section(PROFILE_SECTION)]
    seen_text = False

    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            text = " ".join(block.text.split())
            if not text:
                continue
            style = block.style.name if block.style is not None else ""
            if seen_text and _is_header(text, style):
                sections.append(Section(text.upper()))
            else:
                sections[-1].paragraphs.append(text)
            seen_text = True
        elif isinstance(block, Table):
            rows = _table_rows(block)
            sections[-1].paragraphs.extend(rows)
            seen_text = seen_text or bool(rows)

    return [s for s in sections if s.paragraphs]


def _split_long(paragraph: str, max_words: int) -> list[str]:
    words = paragraph.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def chunk_sections(sections: list[Section], max_words: int = 180) -> list[Chunk]:
    """Pack each section's paragraphs into chunks of about `max_words` words.

    Chunks never cross a section boundary. When a section needs more than one
    chunk, each new chunk repeats the previous chunk's last paragraph so that
    a fact split across the boundary still appears whole in one chunk.
    """
    chunks: list[Chunk] = []
    for section in sections:
        paragraphs = [p for para in section.paragraphs for p in _split_long(para, max_words)]
        current: list[str] = []
        current_words = 0
        for para in paragraphs:
            words = len(para.split())
            if current and current_words + words > max_words:
                chunks.append(Chunk(len(chunks), section.title, "\n".join(current)))
                overlap = current[-1]
                current, current_words = [overlap], len(overlap.split())
                if current_words + words > max_words:  # overlap would overflow
                    current, current_words = [], 0
            current.append(para)
            current_words += words
        if current:
            chunks.append(Chunk(len(chunks), section.title, "\n".join(current)))
    return chunks
