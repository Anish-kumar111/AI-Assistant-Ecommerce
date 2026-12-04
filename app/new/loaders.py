"""Turn policy files (PDF / Markdown / TXT) into titled sections of clean paragraphs.

PDF text extraction loses blank lines, so paragraphs are rebuilt with a few rules:
a numbered heading ("4. Refund timelines"), a bullet ("- ...") or a line that follows
a sentence end starts a new paragraph; other lines are wrapped continuations.
Keeping the section heading lets every chunk carry "Doc title > Section" context,
which noticeably improves retrieval for short chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".pdf", ".md", ".txt"}

_HEADING_RE = re.compile(r"^\d{1,2}\.\s+[A-Z][^.]{2,80}$")   # "4. Refund timelines"
_BULLET_RE = re.compile(r"^[-•*]\s+")
_FOOTER_RE = re.compile(r"^.{0,120}- page \d+$")              # our PDF footer


@dataclass
class Section:
    heading: str
    paragraphs: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(self.paragraphs)


@dataclass
class Document:
    source: str              # file name, e.g. refund_policy.pdf
    title: str
    sections: list[Section]


def _pdf_lines(path: Path) -> list[str]:
    from pypdf import PdfReader

    lines: list[str] = []
    for page in PdfReader(str(path)).pages:
        for ln in (page.extract_text() or "").splitlines():
            ln = ln.strip()
            if ln and not _FOOTER_RE.match(ln):
                lines.append(ln)
    return lines


def _reflow(lines: list[str]) -> list[tuple[str, str]]:
    """Group raw lines into ('heading'|'para', text) blocks."""
    blocks: list[tuple[str, str]] = []
    cur: list[str] = []

    def flush():
        if cur:
            blocks.append(("para", " ".join(cur)))
            cur.clear()

    for ln in lines:
        if _HEADING_RE.match(ln):
            flush()
            blocks.append(("heading", ln))
        elif _BULLET_RE.match(ln):
            flush()
            cur.append(ln)
        elif cur and re.search(r"[.:!?%)]$", cur[-1]):
            flush()
            cur.append(ln)
        else:
            cur.append(ln)
    flush()
    return blocks


def _md_blocks(text: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if para.startswith("#"):
            first, _, rest = para.partition("\n")
            blocks.append(("title" if first.startswith("# ") else "heading",
                           first.lstrip("#").strip()))
            if rest.strip():
                blocks.append(("para", rest.strip()))
        else:
            # Each bullet / table row is its own paragraph so chunks split cleanly.
            for item in re.split(r"\n(?=[-*] |\|)", para):
                blocks.append(("para", " ".join(item.split())))
    return blocks


def load_document(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        lines = _pdf_lines(path)
        title = lines[0] if lines else path.stem
        blocks = _reflow(lines[1:])
    elif suffix == ".md":
        blocks = _md_blocks(path.read_text(encoding="utf-8"))
        title = next((t for k, t in blocks if k == "title"), path.stem)
        blocks = [b for b in blocks if b[0] != "title"]
    else:
        text = path.read_text(encoding="utf-8")
        title = path.stem.replace("_", " ").title()
        blocks = [("para", p.strip()) for p in text.split("\n\n") if p.strip()]

    sections = [Section(heading="Overview")]
    for kind, text in blocks:
        if kind == "heading":
            sections.append(Section(heading=text))
        else:
            sections[-1].paragraphs.append(text)
    sections = [s for s in sections if s.paragraphs]
    return Document(source=path.name, title=title, sections=sections)
