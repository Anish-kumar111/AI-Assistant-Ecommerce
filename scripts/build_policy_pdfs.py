"""Render the policy Markdown sources in data/docs_src/ into PDFs in data/docs/.

The PDFs are what the v1 assistant ingests for RAG. Workflow to change AI behaviour:
    1. edit a file in data/docs_src/ (or drop any PDF/MD/TXT straight into data/docs/)
    2. python scripts/build_policy_pdfs.py
    3. the running API notices the changed file, re-indexes only that file, and
       clears the semantic cache (or call POST /docs/reload to do it immediately).

Supports the small Markdown subset the policies use: #/## headings, "- " bullets,
pipe tables and plain paragraphs. Uses core PDF fonts (latin-1), so write "Rs." not the rupee sign.

Usage:  python scripts/build_policy_pdfs.py [--src data/docs_src] [--out data/docs]
"""

from __future__ import annotations

import argparse
import os
from datetime import UTC, datetime
from pathlib import Path

from fpdf import FPDF

FONT = "Helvetica"


def _latin1(text: str) -> str:
    """Core fonts are latin-1 only; map the few unicode chars we might meet."""
    repl = {"₹": "Rs.", "–": "-", "—": "-", "‘": "'", "’": "'",
            "“": '"', "”": '"', "•": "-", "…": "..."}
    for k, v in repl.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


class PolicyPDF(FPDF):
    def __init__(self, doc_title: str) -> None:
        super().__init__(format="A4")
        self.doc_title = doc_title
        self.set_margins(20, 20, 20)
        self.set_auto_page_break(auto=True, margin=20)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font(FONT, size=8)
        self.set_text_color(120)
        self.cell(0, 8, _latin1(f"{self.doc_title} - page {self.page_no()}"), align="C")
        self.set_text_color(0)


def _render_table(pdf: PolicyPDF, rows: list[str]) -> None:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(set(c) <= {"-", ":", " "} for c in r)]  # drop |---|
    pdf.set_font(FONT, size=10)
    with pdf.table(first_row_as_headings=True, line_height=6) as table:
        for r in cells:
            row = table.row()
            for c in r:
                row.cell(_latin1(c))
    pdf.ln(3)


def build_one(src: Path, out_dir: Path) -> Path | None:
    lines = src.read_text(encoding="utf-8").splitlines()
    title = next((ln[2:].strip() for ln in lines if ln.startswith("# ")), src.stem)
    pdf = PolicyPDF(title)
    pdf.set_title(_latin1(title))
    pdf.set_author("Bazaarly (demo marketplace)")
    # Fixed timestamp -> identical source gives identical bytes, so the assistant's
    # hash-based sync only re-embeds the documents whose text really changed.
    pdf.set_creation_date(datetime(2026, 1, 1, tzinfo=UTC))
    pdf.add_page()

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            _render_table(pdf, block)
            continue
        if line.startswith("# "):
            pdf.set_font(FONT, style="B", size=16)
            pdf.multi_cell(0, 8, _latin1(line[2:]), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font(FONT, style="B", size=12)
            pdf.multi_cell(0, 7, _latin1(line[3:]), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif line.startswith("- "):
            pdf.set_font(FONT, size=10)
            pdf.set_x(pdf.l_margin + 4)
            pdf.multi_cell(0, 5.5, _latin1("- " + line[2:]), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        else:
            pdf.set_font(FONT, size=10)
            pdf.multi_cell(0, 5.5, _latin1(line), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        i += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{src.stem}.pdf"
    data = bytes(pdf.output())
    if out.exists() and out.read_bytes() == data:
        return None                                  # unchanged: don't touch the file
    tmp = out_dir / f".{out.name}.tmp"               # atomic replace: the watcher never
    tmp.write_bytes(data)                            # sees a half-written PDF
    os.replace(tmp, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/docs_src")
    ap.add_argument("--out", default="data/docs")
    args = ap.parse_args()
    sources = sorted(Path(args.src).glob("*.md"))
    if not sources:
        raise SystemExit(f"No .md sources in {args.src}")
    for src in sources:
        out = build_one(src, Path(args.out))
        print(f"built {out}" if out else f"unchanged {src.stem}.pdf")


if __name__ == "__main__":
    main()
